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

WEIGHTS = 'organics_best_model_after_eft.pt'
STATS = 'organics_data.npz'

def find_model_file(filename): #used to find checkpoint and stats
    script_dir = Path(__file__).resolve().parent
    for directory in [script_dir, *script_dir.parents]:
        candidates = [
            directory / filename,
            directory / "Prediction" / "Organics" / filename
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return str(script_dir / filename)

class EndpointEGNNMessage(nn.Module):
    """Equivariant message block that updates atom features and coordinates"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.coord_proj = nn.Linear(hidden_dim, 1)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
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
        centers = torch.linspace(0, self.cutoff, self.rbf_dim, device=d.device, dtype=d.dtype)
        width = (centers[1] - centers[0]).clamp(min=1e-4)
        return torch.exp(-((d - centers) ** 2) / (2 * width * width))

    def forward(self, x, posR, posP, edge_index, static_flags):
        r, c = edge_index
        d_t = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True)
        d_r = torch.linalg.norm(posR[r] - posR[c], dim=1, keepdim=True)
        d_p = torch.linalg.norm(posP[r] - posP[c], dim=1, keepdim=True)
        raw = torch.cat([self._rbf(d_t), self._rbf(d_r), self._rbf(d_p), static_flags], dim=1)
        return self.edge_lin(raw)

class GeneratorTransformerEGNN(nn.Module):
    """Generates TS geometry from R/P features.
    Combines pytorch TransformerConv with EndpointEGNNMessage
    """
    def __init__(self, hidden_dim=256, num_layers=12, rbf_dim=16, cutoff=10.0, dropout=0.1):
        super().__init__()
        self.rbf_dim, self.cutoff = rbf_dim, cutoff
        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.endpoint_node = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.edge_encoder = EndpointFeatureEncoder(rbf_dim, cutoff, hidden_dim)
        self.convs, self.norms, self.egnn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                TransformerConv(hidden_dim, hidden_dim, heads=4, concat=False,
                                edge_dim=hidden_dim, dropout=dropout)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.egnn.append(EndpointEGNNMessage(hidden_dim))
        self.flow_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3)
        )

    def forward(self, atom_types, x0, posR, posP, edge_index, edge_attr):
        """Generate TS coords and latent node features from both endpoints"""
        static_flags = edge_attr[:, -2:]
        endpoint_scalars = torch.cat([
            torch.linalg.norm(x0 - posR, dim=1, keepdim=True),
            torch.linalg.norm(x0 - posP, dim=1, keepdim=True),
        ], dim=1)
        h = self.atom_emb(atom_types) + self.endpoint_node(endpoint_scalars)
        x = x0
        edge_context = self.edge_encoder(x, posR, posP, edge_index, static_flags)
        for conv, norm, egnn_blk in zip(self.convs, self.norms, self.egnn):
            h_res = conv(h, edge_index, edge_context)
            h = norm(h + h_res)
            h, x = egnn_blk(h, x, edge_index, edge_context)
            x = x.clamp(-50.0, 50.0)
            edge_context = self.edge_encoder(x, posR, posP, edge_index, static_flags)
        delta = self.flow_mlp(torch.cat([h, x], dim=-1))
        ts0 = (x + delta).clamp(-50.0, 50.0)
        return h, ts0, static_flags

class EnergyGNN(nn.Module):
    """Predict normalized barrier mean and log variance from generated TS"""
    def __init__(self, hidden_dim=256, rbf_dim=32, cutoff=10.0, layers=6,
                 dropout=0.3, logsig_min=-2.0, logsig_max=0.7,
                 edge_drop=0.15, msg_drop=0.10, endpoints=False, reactive_pool=False):
        super().__init__()
        self.hidden_dim, self.rbf_dim, self.cutoff = hidden_dim, rbf_dim, cutoff
        self.logsig_min, self.logsig_max = float(logsig_min), float(logsig_max)
        self.edge_drop = float(edge_drop)
        self.endpoints, self.reactive_pool = endpoints, reactive_pool
        self.msg_drop = nn.Dropout(float(msg_drop))
        self.node_in = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim), nn.SiLU(), nn.Dropout(dropout)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * rbf_dim + 3 if endpoints else rbf_dim + 2, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.layers = nn.ModuleList([
            nn.ModuleDict(dict(
                msg=nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                ),
                upd=nn.GRUCell(hidden_dim, hidden_dim)
            )) for _ in range(layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * (2 if reactive_pool else 1), hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim * (2 if reactive_pool else 1), hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1)
        )

    def _rbf(self, d, cutoff, dim):
        centers = torch.linspace(0, cutoff, dim, device=d.device)
        w = torch.clamp(centers[1] - centers[0], min=1e-4)
        return torch.exp(-((d - centers) ** 2) / (2 * w * w))

    def forward(self, h_TS, x_TS, edge_index, static_flags, batch, cutoff=None, posR=None, posP=None):
        if cutoff is None: cutoff = self.cutoff
        r, c = edge_index
        dTS = torch.linalg.norm(
            x_TS[r] - x_TS[c], dim=1, keepdim=True
        ).clamp(1e-6, cutoff + 5.0)
        rbf_TS = self._rbf(dTS, cutoff, self.rbf_dim)
        if self.endpoints:
            dR = torch.linalg.norm(posR[r] - posR[c], dim=1, keepdim=True)
            dP = torch.linalg.norm(posP[r] - posP[c], dim=1, keepdim=True)
            features = [rbf_TS, self._rbf(dR, cutoff, self.rbf_dim),
                        self._rbf(dP, cutoff, self.rbf_dim), (dP-dR)/cutoff, static_flags]
        else:
            features = [rbf_TS, static_flags]
        e = self.edge_mlp(torch.cat(features, dim=1))
        reactive = torch.zeros(h_TS.size(0), dtype=torch.bool, device=h_TS.device)
        changed = static_flags.sum(1) > 0
        reactive[r[changed]] = True
        reactive[c[changed]] = True
        if self.training and self.edge_drop > 0.0 and e.size(0) > 0:
            keep = torch.rand(e.size(0), device=e.device) > self.edge_drop
            r, c, e, static_flags = r[keep], c[keep], e[keep], static_flags[keep]
        react_mask = (
            static_flags.sum(1) > 0
            if static_flags.numel() > 0
            else torch.zeros(0, dtype=torch.bool, device=x_TS.device)
        )
        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        rr = torch.zeros(B, device=x_TS.device)
        if r.numel() > 0:
            for g in range(B):
                m = batch[r] == g
                if m.any():
                    rr[g] = react_mask[m].float().mean()
        rr_node = rr[batch].unsqueeze(1)
        x = self.node_in(torch.cat([h_TS, rr_node], dim=1))
        for lyr in self.layers:
            if r.numel() > 0:
                m_ij = lyr["msg"](torch.cat([x[r], e], dim=1))
                m_ij = self.msg_drop(m_ij)
                agg = torch.zeros_like(x)
                agg.index_add_(0, r, m_ij)
            else:
                agg = torch.zeros_like(x)
            x = lyr["upd"](agg, x)
        g = global_mean_pool(x, batch)
        if self.reactive_pool:
            local = global_mean_pool(x[reactive], batch[reactive], size=B)
            count = torch.bincount(batch[reactive], minlength=B)
            local = torch.where(count[:, None] > 0, local, g)
            g = torch.cat([g, local], dim=1)
        mu = self.readout(g).squeeze(-1)
        log_sigma = self.sigma_head(g).squeeze(-1).clamp(self.logsig_min, self.logsig_max)
        return mu, log_sigma

class GenerateTS(nn.Module):
    """Joint TS gen plus energy prediction"""
    def __init__(self, hidden_dim=256, gen_layers=12, rbf_dim=16, cutoff=10.0, dropout=0.2,
                 logsig_min=-2.0, logsig_max=0.7, endpoints=False, reactive_pool=False,
                 energy_dropout=0.3, msg_drop=0.10, energy_layers=6):
        super().__init__()
        #TS model
        self.gen = GeneratorTransformerEGNN(
            hidden_dim=hidden_dim,
            num_layers=gen_layers,
            rbf_dim=rbf_dim,
            cutoff=cutoff,
            dropout=dropout
        )
        #Energy model
        self.energy_head = EnergyGNN(
            hidden_dim=hidden_dim,
            rbf_dim=32,
            cutoff=cutoff,
            layers=energy_layers,
            dropout=energy_dropout,
            logsig_min=logsig_min,
            logsig_max=logsig_max,
            edge_drop=0.15,
            msg_drop=msg_drop, endpoints=endpoints, reactive_pool=reactive_pool
        )

    def forward(self, data):
        h, ts0, static_flags = self.gen(
            data.atom_types,
            data.initial_ts_coords,
            data.posR,
            data.posP,
            data.edge_index,
            data.edge_attr
        )
        mu, log_sigma = self.energy_head(
            h, ts0, data.edge_index, static_flags, data.batch,
            cutoff=self.gen.cutoff, posR=data.posR, posP=data.posP
        )
        return ts0, (mu, log_sigma), h, static_flags

def build_graph(reactant, product):
    """Construct the same endpoint graph as training."""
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
    posR, posP = cr, cp
    cutoff, rbf_dim, bond_thresh = 10.0, 16, 1.6
    c0 = 0.5 * (posR + posP) # midpoint coordinates
    dist_0 = torch.cdist(c0, c0)
    dist_r = torch.cdist(posR, posR)
    dist_p = torch.cdist(posP, posP)
    union_mask = (
        ((dist_0 > 0) & (dist_0 <= cutoff)) |
        ((dist_r > 0) & (dist_r <= cutoff)) |
        ((dist_p > 0) & (dist_p <= cutoff))
    )
    i, j = union_mask.nonzero(as_tuple=True)
    ei = torch.stack([i, j], dim=0)
    centers = torch.linspace(0, cutoff, rbf_dim)
    width = (centers[1] - centers[0]).clamp(min=1e-4)
    def encode_distance(matrix):
        d = matrix[i, j].unsqueeze(1)
        return torch.exp(-((d - centers) ** 2) / (2 * width * width))
    rbf_0 = encode_distance(dist_0)
    rbf_r = encode_distance(dist_r)
    rbf_p = encode_distance(dist_p)
    bond_r = dist_r[i, j] < bond_thresh
    bond_p = dist_p[i, j] < bond_thresh
    rc_break = (bond_r & ~bond_p).float().unsqueeze(1) #bond break flag
    rc_form = (bond_p & ~bond_r).float().unsqueeze(1) #bond form flag
    edge_attr = torch.cat(
        [rbf_0, rbf_r, rbf_p, rc_break, rc_form], dim=1
    )
    return Data(atom_types=z_r, initial_ts_coords=c0, edge_index=ei,
                edge_attr=edge_attr, posR=cr, posP=cp, num_nodes=len(z_r))

def main():
    parser = argparse.ArgumentParser(description="GRETS: predict a TS and activation barrier from endpoint XYZ files.")
    parser.add_argument('--reactant', required=True, type=Path)
    parser.add_argument('--product', required=True, type=Path)
    parser.add_argument('--checkpoint', type=str, default=find_model_file("organics_best_model_after_eft.pt"))
    parser.add_argument('--stats', type=str, default=find_model_file("organics_data.npz"))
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
