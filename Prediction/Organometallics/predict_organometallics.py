"""
GRETS standalone prediction: reactant/product XYZ -> TS XYZ and activation barrier.
Requires PyTorch, PyTorch Geometric, NumPy and ASE. Coordinates are in angstroms.
"""

import sys
import subprocess
import importlib.util

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "torch": "torch",
    "torch_geometric": "torch-geometric",
    "ase": "ase"
}

def prep_enviornment():
    """checks and installs any missing packaged"""
    missing = [
        package_name
        for module_name, package_name in REQUIRED_PACKAGES.items()
        if importlib.util.find_spec(module_name) is None
    ]
    if missing:
        print("Installing missing dependencies: {", ".join(missing)}")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", *missing]
            )
        except subprocess.CalledProcessError:
            sys.exit("Dependency installation failed.")
        importlib.invalidate_caches()
        print("Dependencies installed.")

prep_environment()

import argparse
import csv
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from ase import Atoms
from ase.io import read, write
from ase.data import covalent_radii
from torch_geometric.data import Data, Batch
from torch_geometric.nn import TransformerConv, global_mean_pool

WEIGHTS = 'organometallics_best_model.pt'
STATS = 'organometallics_data.npz'

def find_model_file(filename): #used to find checkpoint and stats
    script_dir = Path(__file__).resolve().parent
    for directory in [script_dir, *script_dir.parents]:
        candidates = [
            directory / filename,
            directory / "Prediction" / "Organometallics" / filename
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return str(script_dir / filename)

def pair_bond_mask(positions: torch.Tensor, atomic_numbers: torch.Tensor, scale: float = 1.05, extra: float = 0.30):
    """Infer bonds from covalent radii and an adjustable distance tolerance"""
    dist = torch.cdist(positions, positions)
    z = atomic_numbers.cpu().numpy().astype(int)
    r = torch.tensor([covalent_radii[zi] if zi < len(covalent_radii) else 0.77 for zi in z],
                     dtype=positions.dtype, device=positions.device)
    thresh = scale * (r[:, None] + r[None, :]) + extra
    mask = (dist > 0) & (dist <= thresh)
    return mask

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

class EndpointEGNNMessage(nn.Module):
    """Equivariant message block that updates atom features and coordinates"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_proj = nn.Linear(hidden_dim, 1)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, x, edge_index, edge_context):
        """Aggregates edge messages at receivers and move coords"""
        r, c = edge_index
        diff = x[r] - x[c]
        dij = torch.linalg.norm(diff, dim=1, keepdim=True).clamp_min(1e-8)
        m_ij = self.edge_mlp(torch.cat([h[r], h[c], edge_context, dij], dim=1))
        step = torch.tanh(self.coord_proj(m_ij)) * 0.05
        delta_x = torch.zeros_like(x)
        delta_x.index_add_(0, r, diff * step)
        agg = torch.zeros_like(h)
        agg.index_add_(0, r, m_ij)
        h_new = self.norm(h + self.node_mlp(agg))
        return h_new, x + delta_x

class EndpointFeatureEncoder(nn.Module):
    """Encode current TS, reactant, and product plus reaction flags"""
    def __init__(self, rbf_dim, cutoff, hidden_dim):
        super().__init__()
        self.rbf_dim = int(rbf_dim)
        self.cutoff = float(cutoff)
        self.edge_lin = nn.Linear(3 * self.rbf_dim + 2, hidden_dim)

    def _rbf(self, d):
        centers = torch.linspace(
            0, self.cutoff, self.rbf_dim, device=d.device, dtype=d.dtype
        )
        width = (centers[1] - centers[0]).clamp(min=1e-4)
        return torch.exp(-((d - centers) ** 2) / (2 * width * width))

    def forward(self, x, posR, posP, edge_index, static_flags):
        r, c = edge_index
        d_t = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True)
        d_r = torch.linalg.norm(posR[r] - posR[c], dim=1, keepdim=True)
        d_p = torch.linalg.norm(posP[r] - posP[c], dim=1, keepdim=True)
        raw = torch.cat(
            [self._rbf(d_t), self._rbf(d_r), self._rbf(d_p), static_flags],
            dim=1,
        )
        return self.edge_lin(raw)

class GeneratorTransformerEGNN(nn.Module):
    """Generates TS geometry from R/P features.
    Combines pytorch TransformerConv with EndpointEGNNMessage
    """
    def __init__(
        self,
        hidden_dim=256,
        num_layers=14,
        rbf_dim=32,
        cutoff=14.0,
        dropout=0.10,
    ):
        super().__init__()
        self.rbf_dim = rbf_dim
        self.cutoff = cutoff
        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.endpoint_node = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_encoder = EndpointFeatureEncoder(rbf_dim, cutoff, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.egnn = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                TransformerConv(
                    hidden_dim,
                    hidden_dim,
                    heads=4,
                    concat=False,
                    edge_dim=hidden_dim,
                    dropout=dropout,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.egnn.append(EndpointEGNNMessage(hidden_dim))
        self.flow_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, atom_types, x0, posR, posP, edge_index, edge_attr):
        """Generate TS coords and latent node features from both endpoints"""
        static_flags = edge_attr[:, -2:]
        endpoint_scalars = torch.cat(
            [
                torch.linalg.norm(x0 - posR, dim=1, keepdim=True),
                torch.linalg.norm(x0 - posP, dim=1, keepdim=True),
            ], dim=1,)
        h = self.atom_emb(atom_types) + self.endpoint_node(endpoint_scalars)
        x = x0
        edge_context = self.edge_encoder(x, posR, posP, edge_index, static_flags)
        for conv, norm, egnn_block in zip(
            self.convs, self.norms, self.egnn):
            h_res = conv(h, edge_index, edge_context)
            h = norm(h + h_res)
            h, x = egnn_block(h, x, edge_index, edge_context)
            x = x.clamp(-50.0, 50.0)
            edge_context = self.edge_encoder(
                x, posR, posP, edge_index, static_flags
            )
        delta = self.flow_mlp(torch.cat([h, x], dim=-1))
        ts0 = (x + delta).clamp(-50.0, 50.0)
        return h, ts0, static_flags

class EnergyHead(nn.Module):
    """Predict the normalized barrier location and log Laplace scale from the generated TS"""
    def __init__(self, hidden_dim=256, rbf_dim=32, dropout=0.30):
        super().__init__()
        self.rbf_dim = rbf_dim
        self.dropout = nn.Dropout(dropout)
        self.node_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        feat_in = 2*rbf_dim + 2
        self.dist_proj = nn.Sequential(nn.Linear(feat_in, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.pre_norm = nn.LayerNorm(2*hidden_dim)
        self.feat = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.logb_head = nn.Linear(hidden_dim, 1)

    def _rbf(self, d, cutoff):
        centers = torch.linspace(0, cutoff, self.rbf_dim, device=d.device)
        w = centers[1] - centers[0]
        w = torch.clamp(w, min=1e-4)
        return torch.exp(-((d - centers)**2) / (2*w*w))

    def forward(self, h, ts_coords, edge_index, static_flags, batch, cutoff=14.0):
        node_pool = global_mean_pool(h, batch)
        node_feat = self.node_proj(node_pool)
        r, c = edge_index
        d = torch.linalg.norm(ts_coords[r] - ts_coords[c], dim=1, keepdim=True)
        d = torch.clamp(d, min=1e-6, max=cutoff + 5.0)
        rbf_all = self._rbf(d, cutoff)
        mb = static_flags[:,0].bool()
        mf = static_flags[:,1].bool()
        m_react = mb | mf
        B = node_pool.size(0)
        rbf_re, rbf_nr, react_fracs, num_atoms = [], [], [], []
        for g in range(B):
            mask_e = (batch[r] == g)
            mask_re = mask_e & m_react
            mask_nr = mask_e & (~m_react)
            re = rbf_all[mask_re].mean(dim=0, keepdim=True) if mask_re.any() else torch.zeros(1, self.rbf_dim, device=d.device)
            nr = rbf_all[mask_nr].mean(dim=0, keepdim=True) if mask_nr.any() else torch.zeros(1, self.rbf_dim, device=d.device)
            ne = mask_e.sum().clamp(min=1)
            frac = (mask_re.sum().float() / ne.float()).view(1,1)
            rbf_re.append(re)
            rbf_nr.append(nr)
            react_fracs.append(frac)
            num_atoms.append(torch.tensor([[(batch==g).sum().item()]], device=d.device, dtype=torch.float))
        rbf_re = torch.cat(rbf_re, dim=0)
        rbf_nr = torch.cat(rbf_nr, dim=0)
        react_fracs = torch.cat(react_fracs, dim=0)
        n_atoms = torch.cat(num_atoms, dim=0)
        n_atoms = n_atoms / 100.0
        dist_feat = torch.cat([rbf_re, rbf_nr, react_fracs, n_atoms], dim=1)
        dist_feat = self.dist_proj(dist_feat)
        z = torch.cat([node_feat, dist_feat], dim=1)
        z = self.pre_norm(z)
        z = self.feat(z)
        mu = self.mu_head(z).squeeze(-1)
        logb = torch.clamp(self.logb_head(z).squeeze(-1), min=-3.0, max=2.3)
        return mu, logb

class Midpoint(nn.Module):
    """Construct the fixed, unbiased midpoint of the aligned endpoints."""
    def forward(self, data):
        alpha = data.posR.new_full((data.num_graphs, 1), 0.5)
        a = alpha[data.batch]
        return (1-a)*data.posR+a*data.posP, alpha

class GenerateTS(nn.Module):
    """Joint TS gen plus energy prediction"""
    def __init__(self, hidden_dim=256, gen_layers=14, rbf_dim=32, cutoff=14.0, dropout=0.10):
        super().__init__()
        #TS model
        self.gen = GeneratorTransformerEGNN(
            hidden_dim=hidden_dim, num_layers=gen_layers,
            rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout
        )
        self.midpoint = Midpoint()
        #Energy model
        self.energy_head = EnergyHead(hidden_dim=hidden_dim, rbf_dim=rbf_dim, dropout=0.30)

    def forward(self, data):
        x0, self.alpha = self.midpoint(data)
        h, ts0, static_flags = self.gen(
            data.atom_types,
            x0,
            data.posR,
            data.posP,
            data.edge_index,
            data.edge_attr,
        )
        mu, logb = self.energy_head(
            h, ts0, data.edge_index, static_flags,
            data.batch, cutoff=self.gen.cutoff)
        return ts0, (mu, logb)


def build_graph(reactant, product):
    """Construct the same endpoint graph as training, without reference labels."""
    z_r = torch.tensor(reactant.get_atomic_numbers(), dtype=torch.long)
    z_p = torch.tensor(product.get_atomic_numbers(), dtype=torch.long)
    if not z_r.equal(z_p):
        raise ValueError("Reactant and product must have matching atom counts and element order.")
    if len(z_r) < 2 or (z_r >= 100).any() or (z_r < 1).any():
        raise ValueError("Expected at least two atoms, with atomic numbers 1–99.")
    cr = torch.tensor(reactant.get_positions(), dtype=torch.float)
    cp = torch.tensor(product.get_positions(), dtype=torch.float)
    if not torch.isfinite(cr).all() or not torch.isfinite(cp).all():
        raise ValueError("Non-finite endpoint coordinates.")
    cp, _ = kabsch_align(cr, cp)
    cutoff, rbf_dim, max_nbrs = 14.0, 32, 24
    bond_scale, bond_extra = 1.05, 0.30
    c0 = 0.5 * (cp + cr)
    dist_0 = torch.cdist(c0, c0)
    dist_r = torch.cdist(cr, cr)
    dist_p = torch.cdist(cp, cp)
    union_mask = (
        ((dist_0 > 0) & (dist_0 <= cutoff)) |
        ((dist_r > 0) & (dist_r <= cutoff)) |
        ((dist_p > 0) & (dist_p <= cutoff))
    )
    edges_i, edges_j = [], []
    for u in range(c0.size(0)):
        nbrs = torch.where(union_mask[u])[0]
        if nbrs.numel() == 0:
            continue
        if max_nbrs and nbrs.numel() > max_nbrs:
            union_dist = torch.minimum(
                dist_0[u, nbrs],
                torch.minimum(dist_r[u, nbrs], dist_p[u, nbrs])
            )
            _, keep = torch.topk(union_dist, k=max_nbrs, largest=False)
            nbrs = nbrs[keep]
        edges_i.append(torch.full((nbrs.numel(),), u, dtype=torch.long))
        edges_j.append(nbrs)
    if not edges_i:
        raise ValueError("No graph edges within cutoff")
    i = torch.cat(edges_i, dim=0)
    j = torch.cat(edges_j, dim=0)
    ei = torch.stack([i, j], dim=0)
    centers = torch.linspace(0, cutoff, rbf_dim)
    width = (centers[1] - centers[0]).clamp(min=1e-4)
    def encode_distance(matrix):
        d_edge = matrix[i, j].unsqueeze(1)
        return torch.exp(-((d_edge - centers) ** 2) / (2 * width * width))
    rbf_0 = encode_distance(dist_0)
    rbf_r = encode_distance(dist_r)
    rbf_p = encode_distance(dist_p)
    bond_r_full = pair_bond_mask(cr, z_r, scale=bond_scale, extra=bond_extra) 
    bond_p_full = pair_bond_mask(cp, z_r, scale=bond_scale, extra=bond_extra)
    bond_r = bond_r_full[i, j] #find bonds in reactant
    bond_p = bond_p_full[i, j] #find bonds in product
    rc_break = (bond_r & ~bond_p).float().unsqueeze(1) #bond break flag
    rc_form  = (bond_p & ~bond_r).float().unsqueeze(1) #bond form flag
    edge_attr = torch.cat(
        [rbf_0, rbf_r, rbf_p, rc_break, rc_form], dim=1
    )
    return Data(atom_types=z_r, initial_ts_coords=c0, edge_index=ei,
                edge_attr=edge_attr, posR=cr, posP=cp, num_nodes=len(z_r))

def main():
    parser = argparse.ArgumentParser(description="GRETS: predict a TS and activation barrier from endpoint XYZ files.")
    parser.add_argument('--reactant', required=True, type=Path)
    parser.add_argument('--product', required=True, type=Path)
    parser.add_argument('--checkpoint', type=str, default=find_model_file("organometallics_best_model.pt"))
    parser.add_argument('--stats', type=str, default=find_model_file("organometallics_data.npz"))
    parser.add_argument('--outdir', type=Path, default=Path('Pred'))
    parser.add_argument('--direction', choices=['forward', 'reverse', 'both'], default='forward')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    with np.load(args.stats, allow_pickle=False) as stats:
        mean = float(stats['Ea_mean_tr'])
        std = float(stats['Ea_std_tr'])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Invalid training normalization statistics')
    model = GenerateTS().to(device)
    try:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(args.checkpoint, map_location='cpu')
    for key in ('model_state_dict', 'state_dict'):
        if key in state:
            state = state[key]
            break
    model.load_state_dict(state, strict=True)
    model.eval()
    reactant = read(args.reactant, index=0)
    product = read(args.product, index=0)
    args.outdir.mkdir(parents=True, exist_ok=True)
    directions = ['forward', 'reverse'] if args.direction == 'both' else [args.direction]
    rows = []
    for direction in directions:
        r, p = (reactant, product) if direction == 'forward' else (product, reactant)
        graph = Batch.from_data_list([build_graph(r, p)]).to(device)
        with torch.inference_mode():
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            output = model(graph)
            if device.type == 'cuda': torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            coords, (mu,_) = output[:2]
            ea = (mu * std + mean).item()
        if not torch.isfinite(coords).all() or not math.isfinite(ea):
            raise RuntimeError('Non-finite model prediction')
        xyz = args.outdir / f'ts_{direction}.xyz'
        write(xyz, Atoms(numbers=graph.atom_types.cpu().numpy(), positions=coords.cpu().numpy()), format='xyz')
        rows.append(dict(direction=direction, E_pred_kcalmol=ea, inference_ms=elapsed, xyz_file=str(xyz)))
        print(f'{direction}: Ea = {ea:.4f} kcal/mol | TS: {xyz}')
    with (args.outdir / 'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == '__main__':
    main()
