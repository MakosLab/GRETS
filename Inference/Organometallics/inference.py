"""GRETS organometallic inference"""
import argparse
import csv
import math
import re
from pathlib import Path
import numpy as np
import torch
from ase.data import covalent_radii
from ase.io import read, write
from .models import GenerateTS

def load_checkpoint(path, device):
  """Support plain state_dict and packaged checkpoints"""
    try:
        loaded = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        loaded = torch.load(path, map_location=device)
    if not isinstance(loaded, dict):
        raise ValueError("Checkpoint must contain a PyTorch state dictionary.")
    config = loaded.get("model_config", {})
    norm = loaded.get("normalization", {})
    state = loaded.get("model_state_dict", loaded.get("state_dict", loaded))
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state, config, norm

def infer_architecture(state):
  """Gets layer count from the state_dict"""
    try:
        hidden = int(state["gen.atom_emb.weight"].shape[1])
        edge_input = int(state["gen.edge_encoder.edge_lin.weight"].shape[1])
    except KeyError as exc:
        raise ValueError("Checkpoint is not the current GRETS model.") from exc
    pattern = re.compile(r"^gen\.convs\.(\d+)\.")
    layers = {
        int(match.group(1)) for key in state
        if (match := pattern.match(key)) is not None
    }
    if not layers:
        raise ValueError("Could not get generator layer count.")
    return hidden, max(layers) + 1, (edge_input - 2) // 3

def load_stats(npz_path, checkpoint_stats):
    aliases = {
        "Ea_mean": ("Ea_mean", "Ea_mean_tr"),
        "Ea_std": ("Ea_std", "Ea_std_tr"),
        "dE_mean": ("dE_mean", "dE_mean_tr"),
        "dE_std": ("dE_std", "dE_std_tr"),
    }
    npz = np.load(npz_path, allow_pickle=False) if npz_path else None
    sources = ([npz] if npz is not None else []) + [checkpoint_stats]
    result = {}
    try:
        for target, names in aliases.items():
            for source in sources:
                for name in names:
                    if name in source:
                        result[target] = float(np.asarray(source[name]).reshape(-1)[0])
                        break
                if target in result:
                    break
            if target not in result:
                raise ValueError(
                    f"Missing {target}. Supply --stats with the training .npz ")
    finally:
        if npz is not None:
            npz.close()
    if result["Ea_std"] <= 0 or result["dE_std"] <= 0:
        raise ValueError("Normalization standard deviations must be positive.")
    return result

def kabsch_align(P_ref: torch.Tensor, Q_pred: torch.Tensor):
    """Align Q onto P and return aligned coordinates plus rmsd"""
    P_cent = P_ref - P_ref.mean(dim=0, keepdim=True)
    Q_cent = Q_pred - Q_pred.mean(dim=0, keepdim=True)
    C = Q_cent.T @ P_cent
    V, S, Wt = torch.linalg.svd(C)
    d = torch.sign(torch.det(V @ Wt))
    D = torch.diag(torch.tensor([1.0, 1.0, d.item()], device=P_ref.device, dtype=P_ref.dtype))
    R = V @ D @ Wt
    Q_rot = Q_cent @ R
    Q_aligned = Q_rot + P_ref.mean(dim=0, keepdim=True)
    rmsd = torch.sqrt(((P_cent - Q_rot) ** 2).mean()).item()
    return Q_aligned, rmsd

def hydroform_alpha(dE_kcalmol: float) -> float:
    """Rxn energy to midpoint weight"""
    a = 0.5 + 0.2 * math.tanh(dE_kcalmol / 15.0)
    return float(max(0.3, min(0.7, a)))

def hydroform_biased_midpoint(cr: torch.Tensor, cp: torch.Tensor, dE_kcalmol: float) -> torch.Tensor:
    """Construct biased midpoint coords using hydroform_alpha"""
    alpha = hydroform_alpha(dE_kcalmol)
    return (1.0 - alpha) * cr + alpha * cp

def pair_bond_mask(positions: torch.Tensor, atomic_numbers: torch.Tensor, scale: float = 1.05, extra: float = 0.30):
    """Infer bonds from covalent radii and an adjustable distance tolerance"""
    dist = torch.cdist(positions, positions)
    z = atomic_numbers.cpu().numpy().astype(int)
    r = torch.tensor([covalent_radii[zi] if zi < len(covalent_radii) else 0.77 for zi in z],
                     dtype=positions.dtype, device=positions.device)
    thresh = scale * (r[:, None] + r[None, :]) + extra
    mask = (dist > 0) & (dist <= thresh)
    return mask

def build_graph(reactant_path, product_path, delta_e, cutoff, rbf_dim, max_neighbors, bond_scale, bond_extra, device,):
    """Creates atom graphs"""
    reactant_atoms = read(str(reactant_path))
    product_atoms = read(str(product_path))
    z_r_np = np.asarray(reactant_atoms.get_atomic_numbers())
    z_p_np = np.asarray(product_atoms.get_atomic_numbers())
    if len(z_r_np) != len(z_p_np):
        raise ValueError(f"R/P atom-count mismatch: {len(z_r_np)} vs {len(z_p_np)}.")
    if not np.array_equal(z_r_np, z_p_np):
        raise ValueError(
            "Reactant and product must have identical atom ordering. The training "
            "pipeline assumes coordinate-wise atom correspondence."
        )
    z = torch.as_tensor(z_r_np, dtype=torch.long, device=device)
    pos_r = torch.as_tensor(reactant_atoms.positions, dtype=torch.float32, device=device)
    pos_p_raw = torch.as_tensor(product_atoms.positions, dtype=torch.float32, device=device)
    pos_p, _ = kabsch_align(pos_r, pos_p_raw)
    midpoint, alpha = biased_midpoint(pos_r, pos_p, delta_e)
    dist_0 = torch.cdist(midpoint, midpoint)
    dist_r = torch.cdist(pos_r, pos_r)
    dist_p = torch.cdist(pos_p, pos_p)
    union = (
        ((dist_0 > 0) & (dist_0 <= cutoff))
        | ((dist_r > 0) & (dist_r <= cutoff))
        | ((dist_p > 0) & (dist_p <= cutoff))
    )
    edges_i, edges_j = [], []
    for atom_index in range(midpoint.size(0)):
        neighbors = torch.where(union[atom_index])[0]
        if neighbors.numel() == 0:
            continue
        if max_neighbors and neighbors.numel() > max_neighbors:
            union_distance = torch.minimum(
                dist_0[atom_index, neighbors],
                torch.minimum(
                    dist_r[atom_index, neighbors],
                    dist_p[atom_index, neighbors],
                ),
            )
            _, keep = torch.topk(
                union_distance, k=max_neighbors, largest=False
            )
            neighbors = neighbors[keep]
        edges_i.append(torch.full(
            (neighbors.numel(),), atom_index,
            dtype=torch.long, device=device,
        ))
        edges_j.append(neighbors)
    if not edges_i:
        raise ValueError("No graph edges found; check coordinates and cutoff.")
    i, j = torch.cat(edges_i), torch.cat(edges_j)
    edge_index = torch.stack([i, j])
    centers = torch.linspace(0, cutoff, rbf_dim, device=device)
    width = (centers[1] - centers[0]).clamp(min=1e-4)

    def encode(matrix):
        distance = matrix[i, j].unsqueeze(1)
        return torch.exp(-((distance - centers) ** 2) / (2 * width * width))
    bond_r = pair_bond_mask(pos_r, z, bond_scale, bond_extra)[i, j]
    bond_p = pair_bond_mask(pos_p, z, bond_scale, bond_extra)[i, j]
    edge_attr = torch.cat([
        encode(dist_0),
        encode(dist_r),
        encode(dist_p),
        (bond_r & ~bond_p).float().unsqueeze(1),
        (bond_p & ~bond_r).float().unsqueeze(1),
    ], dim=1)
    return {
        "atoms": reactant_atoms,
        "z": z,
        "pos_r": pos_r,
        "pos_p": pos_p,
        "midpoint": midpoint,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "batch": torch.zeros(len(z), dtype=torch.long, device=device),
        "delta_e": float(delta_e),
        "alpha": alpha,
    }

def predict(model, graph, stats):
    with torch.inference_mode():
        h, ts, flags = model.gen(
            graph["z"], graph["midpoint"], graph["pos_r"], graph["pos_p"],
            graph["edge_index"], graph["edge_attr"],
        )
        mu, log_b = model.energy_head(h, ts, graph["edge_index"], flags, graph["batch"],
            cutoff=model.gen.cutoff,
        )
    barrier = float(mu.item() * stats["Ea_std"] + stats["Ea_mean"])
    #Model calls this output logb; report exp(logb) as an energy scale
    energy_scale = float(math.exp(log_b.item()) * stats["Ea_std"])
    return ts.cpu().numpy(), barrier, energy_scale

def input_rows(args):
    if args.batch_csv:
        batch_path = Path(args.batch_csv).resolve()
        with batch_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("Batch CSV is empty.")
        missing = {"reactant", "product", "delta_e"} - set(rows[0])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        for index, row in enumerate(rows, 1):
            yield {
                "id": row.get("id", "").strip() or f"reaction_{index}",
                "reactant": batch_path.parent / row["reactant"],
                "product": batch_path.parent / row["product"],
                "delta_e": float(row["delta_e"]),
            }
    else:
        yield {
            "id": args.id or "prediction",
            "reactant": Path(args.reactant),
            "product": Path(args.product),
            "delta_e": float(args.delta_e),
        }

def parse_args():
    parser = argparse.ArgumentParser(description="Run GRETS organometallic TS and barrier inference.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reactant", "-r")
    mode.add_argument("--batch-csv")
    parser.add_argument("--product", "-p")
    parser.add_argument(
        "--delta-e", type=float,
        help="Product minus reactant energy in kcal/mol",
    )
    parser.add_argument("--id")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", help="Training output .npz")
    parser.add_argument("--outdir", default="grets_organometallic_predictions")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--max-neighbors", type=int, default=24)
    parser.add_argument("--bond-scale", type=float, default=1.05)
    parser.add_argument("--bond-extra", type=float, default=0.30)
    parser.add_argument("--dropout", type=float, default=0.10)
    args = parser.parse_args()
    if not args.batch_csv and (args.product is None or args.delta_e is None):
        parser.error("single mode requires --product and --delta-e")
    return args

def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        device = torch.device(args.device)
    state, saved_config, saved_stats = load_checkpoint(args.checkpoint, device)
    hidden_i, layers_i, rbf_i = infer_architecture(state)
    hidden = int(saved_config.get("hidden_dim", hidden_i))
    layers = int(saved_config.get("gen_layers", layers_i))
    rbf_dim = int(saved_config.get("rbf_dim", rbf_i))
    cutoff = float(
        args.cutoff if args.cutoff is not None
        else saved_config.get("cutoff", 14.0)
    )
    model = GenerateTS(
        hidden_dim=hidden,
        gen_layers=layers,
        rbf_dim=rbf_dim,
        cutoff=cutoff,
        dropout=float(saved_config.get("dropout", args.dropout)),
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    stats = load_stats(args.stats, saved_stats)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in input_rows(args):
        graph = build_graph(
            row["reactant"], row["product"], row["delta_e"], cutoff,
            rbf_dim, args.max_neighbors, args.bond_scale, args.bond_extra,
            device,
        )
        coordinates, barrier, energy_scale = predict(model, graph, stats)
        ts_path = outdir / f"{row['id']}_ts.xyz"
        atoms = graph["atoms"].copy()
        atoms.positions = coordinates
        atoms.info.clear()
        atoms.info["GRETS_Ea_kcal_mol"] = barrier
        atoms.info["GRETS_energy_scale_kcal_mol"] = energy_scale
        write(str(ts_path), atoms, format="extxyz")
        results.append({
            "id": row["id"],
            "reactant": str(row["reactant"]),
            "product": str(row["product"]),
            "delta_e_kcal_mol": row["delta_e"],
            "midpoint_alpha": graph["alpha"],
            "Ea_pred_kcal_mol": barrier,
            "learned_energy_scale_kcal_mol": energy_scale,
            "predicted_ts": str(ts_path),
        })
        print(
            f"{row['id']}: Ea={barrier:.2f} kcal/mol, "
            f"energy_scale={energy_scale:.2f} kcal/mol, "
            f"alpha={graph['alpha']:.3f} -> {ts_path}"
        )
    result_path = outdir / "predictions.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results: {result_path}")
    print(
        f"Device={device}; hidden={hidden}; layers={layers}; "
        f"rbf_dim={rbf_dim}; cutoff={cutoff}; max_neighbors={args.max_neighbors}"
    )

if __name__ == "__main__":
    main()
