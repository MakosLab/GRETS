"""GRETS inference script"""
import argparse
import csv
import re
from pathlib import Path
import numpy as np
import torch
from ase.io import read, write
from .models import GenerateTS

def load_checkpoint(path, device):
    """Support plain state_dict and packaged checkpoints."""
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    if not isinstance(obj, dict):
        raise ValueError("Checkpoint must contain a PyTorch state dictionary.")
    config = obj.get("model_config", {})
    norm = obj.get("normalization", {})
    state = obj.get("model_state_dict", obj.get("state_dict", obj))
    if state and all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return state, config, norm

def infer_architecture(state):
    """Gets layer count from the state_dict."""
    try:
        hidden = int(state["gen.atom_emb.weight"].shape[1])
        edge_input = int(state["gen.edge_encoder.edge_lin.weight"].shape[1])
    except KeyError as exc:
        raise ValueError("Checkpoint is not the current GRETS model.") from exc
    pattern = re.compile(r"^gen\.convs\.(\d+)\.")
    layer_ids = {
        int(match.group(1)) for key in state
        if (match := pattern.match(key)) is not None
    }
    if not layer_ids:
        raise ValueError("Could not get generator layer count.")
    return hidden, max(layer_ids) + 1, (edge_input - 2) // 3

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
                        result[target] = float(
                            np.asarray(source[name]).reshape(-1)[0]
                        )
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

def build_graph(r_path, p_path, delta_e, cutoff, rbf_dim, bond_thresh, device):
    """Creates endpoint graph construction."""
    r_atoms, p_atoms = read(str(r_path)), read(str(p_path))
    z_r = np.asarray(r_atoms.get_atomic_numbers())
    z_p = np.asarray(p_atoms.get_atomic_numbers())
    if len(z_r) != len(z_p):
        raise ValueError(f"R/P atom-count mismatch: {len(z_r)} vs {len(z_p)}.")
    if not np.array_equal(z_r, z_p):
        raise ValueError(
            "Reactant and product must have identical atoms in identical order."
        )
    pos_r = torch.as_tensor(r_atoms.positions, dtype=torch.float32, device=device)
    pos_p = torch.as_tensor(p_atoms.positions, dtype=torch.float32, device=device)
    midpoint = 0.5 * (pos_r + pos_p)
    dist_0 = torch.cdist(midpoint, midpoint)
    dist_r = torch.cdist(pos_r, pos_r)
    dist_p = torch.cdist(pos_p, pos_p)
    union = (
        ((dist_0 > 0) & (dist_0 <= cutoff))
        | ((dist_r > 0) & (dist_r <= cutoff))
        | ((dist_p > 0) & (dist_p <= cutoff))
    )
    i, j = union.nonzero(as_tuple=True)
    if i.numel() == 0:
        raise ValueError("No graph edges found.")
    edge_index = torch.stack([i, j])
    centers = torch.linspace(0, cutoff, rbf_dim, device=device)
    width = (centers[1] - centers[0]).clamp(min=1e-4)
    def rbf(matrix):
        d = matrix[i, j].unsqueeze(1)
        return torch.exp(-((d - centers) ** 2) / (2 * width * width))
    bond_r = dist_r[i, j] < bond_thresh
    bond_p = dist_p[i, j] < bond_thresh
    edge_attr = torch.cat([
        rbf(dist_0), rbf(dist_r), rbf(dist_p),
        (bond_r & ~bond_p).float().unsqueeze(1),
        (bond_p & ~bond_r).float().unsqueeze(1),
    ], dim=1)
    return {
        "atoms": r_atoms,
        "z": torch.as_tensor(z_r, dtype=torch.long, device=device),
        "midpoint": midpoint,
        "pos_r": pos_r,
        "pos_p": pos_p,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "batch": torch.zeros(len(z_r), dtype=torch.long, device=device),
        "delta_e": float(delta_e),
    }

def predict(model, graph, stats):
    d_e = (graph["delta_e"] - stats["dE_mean"]) / stats["dE_std"]
    d_e = torch.tensor([[d_e]], dtype=torch.float32, device=graph["z"].device)
    with torch.inference_mode():
        h, ts, flags = model.gen(
            graph["z"], graph["midpoint"], graph["pos_r"], graph["pos_p"],
            graph["edge_index"], graph["edge_attr"],
        )
        mu, log_var = model.energy_head(
            h, ts, graph["edge_index"], flags, d_e, graph["batch"],
            cutoff=model.gen.cutoff,
        )
    barrier = float(mu.item() * stats["Ea_std"] + stats["Ea_mean"])
    sigma = float(np.exp(0.5 * log_var.item()) * stats["Ea_std"])
    return ts.cpu().numpy(), barrier, sigma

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
        for n, row in enumerate(rows, 1):
            yield {
                "id": row.get("id", "").strip() or f"reaction_{n}",
                "reactant": batch_path.parent / row["reactant"],
                "product": batch_path.parent / row["product"],
                "delta_e": float(row["delta_e"]),
            }
    else:
        yield {
            "id": args.id or "prediction",
            "reactant": Path(args.reactant),
            "product": Path(args.product),
            "delta_e": args.delta_e,
        }

def parse_args():
    parser = argparse.ArgumentParser(description="Predict TS geometry and activation barrier with GRETS.")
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
    parser.add_argument("--outdir", default="grets_predictions")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--bond-threshold", type=float, default=1.6)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--logsig-min", type=float, default=-2.0)
    parser.add_argument("--logsig-max", type=float, default=0.7)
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
        else saved_config.get("cutoff", 10.0)
    )
    model = GenerateTS(
        hidden_dim=hidden,
        gen_layers=layers,
        rbf_dim=rbf_dim,
        cutoff=cutoff,
        dropout=float(saved_config.get("dropout", args.dropout)),
        logsig_min=float(saved_config.get("logsig_min", args.logsig_min)),
        logsig_max=float(saved_config.get("logsig_max", args.logsig_max)),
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
            rbf_dim, args.bond_threshold, device,
        )
        coords, barrier, sigma = predict(model, graph, stats)
        ts_path = outdir / f"{row['id']}_ts.xyz"
        atoms = graph["atoms"].copy()
        atoms.positions = coords
        atoms.info.clear()
        atoms.info["GRETS_Ea_kcal_mol"] = barrier
        atoms.info["GRETS_sigma_kcal_mol"] = sigma
        write(str(ts_path), atoms, format="extxyz")
        results.append({
            "id": row["id"],
            "reactant": str(row["reactant"]),
            "product": str(row["product"]),
            "delta_e_kcal_mol": row["delta_e"],
            "Ea_pred_kcal_mol": barrier,
            "uncertainty_1sigma_kcal_mol": sigma,
            "predicted_ts": str(ts_path),
        })
        print(
            f"{row['id']}: Ea={barrier:.2f} kcal/mol, "
            f"1sigma={sigma:.2f} kcal/mol -> {ts_path}"
        )
    result_path = outdir / "predictions.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results: {result_path}")
    print(
        f"Device={device}; hidden={hidden}; layers={layers}; "
        f"rbf_dim={rbf_dim}; cutoff={cutoff}"
    )

if __name__ == "__main__":
    main()
