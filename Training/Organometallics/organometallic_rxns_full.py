"""
GRETS organometallic transition state and activation barrier prediction.
"""

import time
import os
import math
import argparse
import json
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.data import covalent_radii
from torch.utils.data import Dataset, Subset, ConcatDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.model_selection import StratifiedShuffleSplit

def _safe(x):
    """
    Replaces NaN and infinite values, if they arise, with finite values.
    Safeguard only
    """
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

def cutoff_rbf(dist, cutoff, num_rbf, max_nbrs=0):
    """Constructs graph edges and RBF distance features"""
    centers = torch.linspace(0, cutoff, num_rbf, device=dist.device)
    w = centers[1] - centers[0]
    n = dist.size(0)
    mask = (dist > 0) & (dist <= cutoff)
    edges_i, edges_j, ds = [], [], []
    for u in range(n):
        nbrs = torch.where(mask[u])[0]
        if nbrs.numel() == 0:
            continue
        dij = dist[u, nbrs]
        if max_nbrs and nbrs.numel() > max_nbrs:
            vals, idx = torch.topk(dij, k=max_nbrs, largest=False)
            nbrs = nbrs[idx]
            dij = vals
        edges_i.append(torch.full((nbrs.numel(),), u, dtype=torch.long, device=dist.device))
        edges_j.append(nbrs)
        ds.append(dij)
    if len(edges_i) == 0:
        return torch.zeros((2,0), dtype=torch.long, device=dist.device), torch.zeros((0, num_rbf), device=dist.device)
    i = torch.cat(edges_i, dim=0)
    j = torch.cat(edges_j, dim=0)
    d = torch.cat(ds, dim=0).unsqueeze(1)
    rbf = torch.exp(-((d - centers)**2) / (2 * w * w))
    return torch.stack([i, j], dim=0), rbf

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

class ReactionTSDataset(Dataset):
    """
    Load endpoint/TS structures and convert each reaction to a PyG graph.
    Expected geometry names are <ID>_reactant.xyz, <ID>_product.xyz and <ID>_ts.xyz. 
    """
    def __init__(self, root, csv_name='Hydroform_energies_kcal.csv', geom_dir='Hydroform_xyz',
                 cutoff=14.0, rbf_dim=32, max_nbrs=24, bond_scale=1.05, bond_extra=0.30,
                 strict_elements=True, verbose=True):
        csv_path = os.path.join(root, csv_name)
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path, dtype={'name': str})
        req = {'name', 'f_barr'}
        missing = req - set(df.columns)
        if missing:
            raise ValueError(f"CSV {csv_path} missing columns: {missing}")
        Ea_vals = df['f_barr'].values
        self.Ea_mean, self.Ea_std = Ea_vals.mean(), Ea_vals.std()
        self.cutoff = float(cutoff)
        self.rbf_dim = int(rbf_dim)
        self.max_nbrs = int(max_nbrs) if max_nbrs is not None else 0
        self.bond_scale = float(bond_scale)
        self.bond_extra = float(bond_extra)
        self.data_list, self.raw_Ea = [], []
        for row in df.itertuples(index=False):
            rid = getattr(row, 'name')
            Ea = float(getattr(row, 'f_barr'))
            try:
                r_atoms  = read(os.path.join(root, geom_dir, f"{rid}_reactant.xyz"))
                p_atoms  = read(os.path.join(root, geom_dir, f"{rid}_product.xyz"))
                ts_atoms = read(os.path.join(root, geom_dir, f"{rid}_ts.xyz"))
            except FileNotFoundError:
                if verbose:
                    print(f"[SKIP] {rid}: one or more XYZ files missing in {geom_dir}")
                continue
            cr  = torch.tensor(r_atoms.get_positions(), dtype=torch.float)
            cp  = torch.tensor(p_atoms.get_positions(), dtype=torch.float)
            cts = torch.tensor(ts_atoms.get_positions(), dtype=torch.float)
            z_r = torch.tensor(r_atoms.get_atomic_numbers(), dtype=torch.long)
            z_p = torch.tensor(p_atoms.get_atomic_numbers(), dtype=torch.long)
            z_t = torch.tensor(ts_atoms.get_atomic_numbers(), dtype=torch.long)
            n_r, n_p, n_t = cr.shape[0], cp.shape[0], cts.shape[0]
            if not (n_r == n_p == n_t):
                if verbose:
                    print(f"[SKIP] {rid}: atom counts differ (R={n_r}, P={n_p}, TS={n_t})")
                continue
            if strict_elements:
                if not (z_r.equal(z_p) and
                        z_r.equal(z_t)):
                    if verbose:
                        print(f"[SKIP] {rid}: atom element order differs across R/P/TS")
                    continue
            cp, _ = kabsch_align(cr, cp)
            cts, _ = kabsch_align(cr, cts)
            # Unbiased midpoint, no reaction energy is required.
            c0 = 0.5 * (cp + cr)
            dist_0 = torch.cdist(c0, c0)
            dist_r = torch.cdist(cr, cr)
            dist_p = torch.cdist(cp, cp)
            union_mask = (
                ((dist_0 > 0) & (dist_0 <= self.cutoff)) |
                ((dist_r > 0) & (dist_r <= self.cutoff)) |
                ((dist_p > 0) & (dist_p <= self.cutoff))
            )
            edges_i, edges_j = [], []
            for u in range(c0.size(0)):
                nbrs = torch.where(union_mask[u])[0]
                if nbrs.numel() == 0:
                    continue
                if self.max_nbrs and nbrs.numel() > self.max_nbrs:
                    union_dist = torch.minimum(
                        dist_0[u, nbrs],
                        torch.minimum(dist_r[u, nbrs], dist_p[u, nbrs])
                    )
                    _, keep = torch.topk(union_dist, k=self.max_nbrs, largest=False)
                    nbrs = nbrs[keep]
                edges_i.append(torch.full((nbrs.numel(),), u, dtype=torch.long))
                edges_j.append(nbrs)
            if not edges_i:
                if verbose:
                    print(f"[SKIP] {rid}: no edges within cutoff")
                continue
            i = torch.cat(edges_i, dim=0)
            j = torch.cat(edges_j, dim=0)
            ei = torch.stack([i, j], dim=0)
            centers = torch.linspace(0, self.cutoff, self.rbf_dim)
            width = (centers[1] - centers[0]).clamp(min=1e-4)
            def encode_distance(matrix):
                d_edge = matrix[i, j].unsqueeze(1)
                return torch.exp(-((d_edge - centers) ** 2) / (2 * width * width))
            rbf_0 = encode_distance(dist_0)
            rbf_r = encode_distance(dist_r)
            rbf_p = encode_distance(dist_p)
            bond_r_full = pair_bond_mask(cr, z_r, scale=self.bond_scale, extra=self.bond_extra) 
            bond_p_full = pair_bond_mask(cp, z_r, scale=self.bond_scale, extra=self.bond_extra)
            bond_r = bond_r_full[i, j] #find bonds in reactant
            bond_p = bond_p_full[i, j] #find bonds in product
            rc_break = (bond_r & ~bond_p).float().unsqueeze(1) #bond break flag
            rc_form  = (bond_p & ~bond_r).float().unsqueeze(1) #bond form flag
            edge_attr = torch.cat(
                [rbf_0, rbf_r, rbf_p, rc_break, rc_form], dim=1
            )
            data = Data(
                atom_types=z_r,
                initial_ts_coords=c0,
                edge_index=ei,
                edge_attr=edge_attr,
                true_ts_coords=cts,
                true_Ea_norm=torch.tensor((Ea - self.Ea_mean) / max(self.Ea_std, 1e-8), dtype=torch.float),
            )
            data.posR, data.posP = cr, cp
            data.edge_change = ((rc_break + rc_form).squeeze(1) > 0)
            data.num_nodes = z_r.size(0)
            data.Ea_mean, data.Ea_std = self.Ea_mean, self.Ea_std
            data.rid = rid
            data._Ea = Ea
            self.data_list.append(data)
            self.raw_Ea.append(Ea)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def set_stats(self, Ea_mean, Ea_std):
        """Apply training set normalization statistics to each graph"""
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d._Ea - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std

def kabsch_rmsds_batch(ts_pred, ts_true, batch):
    """Compute one Kabsch RMSD per graph in a PyG mini-batch."""
    B = int(batch.max().item()) + 1
    out = []
    for g in range(B):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        _, r = kabsch_align(ts_true[idx], ts_pred[idx])
        out.append(r)
    return out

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
    """
    Generates TS geometry from R/P features.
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
        #Each atom receives displacement magnitude from both R/P
        endpoint_scalars = torch.cat(
            [
                torch.linalg.norm(x0 - posR, dim=1, keepdim=True),
                torch.linalg.norm(x0 - posP, dim=1, keepdim=True),
            ], dim=1,)
        h = self.atom_emb(atom_types) + self.endpoint_node(endpoint_scalars)
        x = x0
        edge_context = self.edge_encoder(x, posR, posP, edge_index, static_flags)
        #Alternate global graph attention with coord updates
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
        #Separate edge-distance summaries for changed and unchanged edges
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
        # Batch-independent scaling; identical features for batch size 1 or larger.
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
        # Retain the arithmetic of the selected capacity-study baseline.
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

def laplace_nll(mu, logb, target):
    """Laplace NLL (excluding the constant log(2)). logb is log scale, not log variance."""
    return _safe((torch.exp(-logb) * torch.abs(target - mu) + logb).mean())

def train_one_epoch(model, loader, optimizer, scheduler, device, e_w=0.10,
                    reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0):
    """Train full model for one epoch"""
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, E_out = model(data)
        E_mu, E_logb = E_out
        edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
        r, c = data.edge_index
        reactive_nodes = torch.zeros(ts0.size(0), device=ts0.device, dtype=torch.bool)
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True)
            reactive_nodes.index_fill_(0, c[edge_change], True)
         #Emphasize atoms participating in bond changes
        w = torch.ones(ts0.size(0), device=ts0.device)
        w[reactive_nodes] = reactive_atom_weight
        coord_err = (ts0 - data.true_ts_coords)**2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        pred_d = torch.linalg.norm(ts0[r] - ts0[c], dim=1)
        true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        #Laplace NLL
        loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
        loss = geom_ref_w*loss_geom_ref + dist_w*loss_dist + e_w*loss_e
        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, e_w=0.10,
                       reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75):
    """Evaluate objective without gradient updates"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, E_out = model(data)
            E_mu, E_logb = E_out
            edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
            r, c = data.edge_index
            reactive_nodes = torch.zeros(ts0.size(0), device=ts0.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True)
                reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(ts0.size(0), device=ts0.device)
            w[reactive_nodes] = reactive_atom_weight
            coord_err = (ts0 - data.true_ts_coords)**2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            pred_d = torch.linalg.norm(ts0[r] - ts0[c], dim=1)
            true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
            total_loss += float(
                (geom_ref_w*loss_geom_ref + dist_w*loss_dist + e_w*loss_e).detach().cpu())
    return total_loss / max(1, len(loader))

def evaluate(model, loader, device):
    """Return RMSD, MAE, and R^2
    Used for training and validation"""
    model.eval()
    rmsds, maes, preds, trues = [], [], [], [] #empty list for eval.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, E_out = model(data)
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(ts0, data.true_ts_coords, data.batch)) #calc and append rmsd
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist()) #calc and append mae
            preds.extend(E_p.tolist()) #save pred energies
            trues.extend(E_t.tolist()) #save true energies
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan') #average rmsd
    mae_avg  = float(np.mean(maes)) if maes else float('nan') #average mae
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    return rmsd_avg, mae_avg, r2

def evaluate_with_timing(model, loader, device):
    """Evaluate metrics and synchronized end-to-end inference time per graph
    Used for internal and external test sets"""
    model.eval()
    rmsds, maes, preds, trues, times = [], [], [], [], []
    with torch.no_grad():
        for _ in range(2):
            for d in loader:
                d = d.to(device)
                _ = model(d)
                break
        for data in loader:
            data = data.to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ts0, E_out = model(data)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0))
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(ts0, data.true_ts_coords, data.batch))
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist())
            preds.extend(E_p.tolist())
            trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan')
    mae_avg  = float(np.mean(maes)) if maes else float('nan')
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    avg_ms = 1000.0 * (np.mean(times) if times else float('nan'))
    total_s = float(np.sum(times)) if times else float('nan')
    return rmsd_avg, mae_avg, r2, avg_ms, total_s, times

def evaluate_with_details(model, loader, device, save_xyz_prefix=None, per_sample_times=None, csv_path=None):
    """Create per-reaction metrics and optionally export predicted TS XYZ files.
    Use a batch size of one so that the reaction ID and coordinates correspond.
    """
    model.eval()
    rows = []
    t_iter = iter(per_sample_times) if per_sample_times is not None else None
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            if data.num_graphs != 1:
                raise ValueError('Per-reaction export requires batch_size=1')
            ts0, E_out = model(data)
            E_mu, E_logb = E_out
            rid = data.rid if isinstance(data.rid, str) else data.rid[0]
            n_atoms = int(data.true_ts_coords.shape[0])
            _, rmsd = kabsch_align(data.true_ts_coords, ts0)
            _, initial_rmsd = kabsch_align(data.true_ts_coords, data.initial_ts_coords)
            E_pred = float((E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            E_true = float((data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            # Laplace scale b in kcal/mol; standard deviation is sqrt(2)*b.
            scale = float((E_logb.exp() * data.Ea_std).detach().cpu().numpy().ravel()[0])
            mae = abs(E_true - E_pred)
            row = {
                'rid': rid,
                'n_atoms': n_atoms,
                'rmsd_A_kabsch': rmsd,
                'E_pred_kcalmol': E_pred,
                'E_true_kcalmol': E_true,
                'mae_kcalmol': mae,
                'initial_rmsd_A_kabsch': initial_rmsd,
                'signed_error_kcalmol': E_pred - E_true,
                'laplace_b_kcalmol': scale,
                'pred_std_kcalmol': math.sqrt(2.0) * scale,
                'split_index': len(rows),
            }
            if t_iter is not None:
                row['inference_ms'] = 1000.0 * next(t_iter)
            rows.append(row)
            if save_xyz_prefix is not None:
                nums = data.atom_types.cpu().numpy()
                coords = ts0.cpu().numpy()
                atoms = Atoms(numbers=nums, positions=coords)
                path = Path(f'{save_xyz_prefix}{rid}.xyz')
                if path.exists():
                    path = Path(f'{save_xyz_prefix}{rid}_{len(rows)-1}.xyz')
                write(str(path), atoms, format='xyz')
                row['xyz_file'] = path.name
    if csv_path is not None:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    return rows

def split_indices(dataset):
    """Stratified 90/5/5 split, keeping duplicate reaction IDs, if present, in the same partition."""
    groups = {}
    for i, d in enumerate(dataset.data_list):
        groups.setdefault(d.rid, []).append(i)
    keys = list(groups)
    vals = np.array([np.mean([dataset.raw_Ea[i] for i in groups[k]]) for k in keys])
    bins = pd.qcut(vals, q=10, labels=False, duplicates='drop')
    a, hold = next(StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0).split(np.zeros(len(keys)), bins))
    b, c = next(StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=0).split(np.zeros(len(hold)), bins[hold]))
    return tuple(np.array([i for j in ids for i in groups[keys[j]]], dtype=int) for ids in (a, hold[b], hold[c]))

if __name__ == '__main__':
    #Executes training, validation, testing, and exports all results.
    print("Starting")
    t_py_start = time.time()
    parser = argparse.ArgumentParser()
    #Arguments that can be modified in submission script
    parser.add_argument('--root',  type=str,   default='/data/hherndon/Hydroform_data')
    parser.add_argument('--csv',   type=str,   default='Hydroform_energies_kcal.csv')
    parser.add_argument('--geom_dir', type=str, default='Hydroform_xyz')
    parser.add_argument('--test_root', type=str, default='/data/hherndon/Hydroform_data')
    parser.add_argument('--test_csv',  type=str, default='Hydroform_test_energies.csv')
    parser.add_argument('--test_geom_dir', type=str, default='Hydroform_test_xyz')
    parser.add_argument('--batch', type=int,   default=12)
    parser.add_argument('--epochs',type=int,   default=500)
    parser.add_argument('--lr',    type=float, default=1e-4)
    parser.add_argument('--hidden',type=int,   default=256)
    parser.add_argument('--gen_layers', type=int, default=14)
    parser.add_argument('--cutoff', type=float, default=14.0)
    parser.add_argument('--rbf_dim', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--outdir', type=str, default='Hydroform_final_results')
    parser.add_argument('--xyz_dir', type=str, default=None)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--max_nbrs', type=int, default=24)
    parser.add_argument('--bond_scale', type=float, default=1.05)
    parser.add_argument('--bond_extra', type=float, default=0.30)
    parser.add_argument(
        '--pretrained',
        type=str,
        default=None,
        help='Path to pretrained GRETS state_dict or full checkpoint'
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument("--energy_weight", type=float, default=0.10)
    parser.add_argument('--check_reference_split', action='store_true',
                        help='Check that the dataset reproduces the selected capacity-study split and normalization')
    parser.add_argument('--history', type=str, default=None,
                        help='Optional training_history.csv from the same checkpoint for --eval_only')
    args = parser.parse_args()
    if args.xyz_dir is None:
        args.xyz_dir = os.path.join(args.outdir, 'xyz')
    # Create a fresh output directory so no previous checkpoints can be overwritten.
    if os.path.isdir(args.outdir) and os.listdir(args.outdir):
        parser.error(f'Output directory is not empty: {args.outdir}. Choose a new --outdir.')
    if args.history and not args.eval_only:
        parser.error('--history is only used with --eval_only')
    if args.energy_weight < 0:
        parser.error("--energy_weight must be nonnegative")
    if args.eval_only and not args.pretrained:
        parser.error('--eval_only requires --pretrained')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#Load dataset and make graphs
    dataset = ReactionTSDataset(args.root, csv_name=args.csv, geom_dir=args.geom_dir,
                                cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)
    train_idx, val_idx, test_idx = split_indices(dataset)
#Normalization stats from training ONLY, leakage = bad
    Ea_train = np.array([dataset.data_list[i]._Ea for i in train_idx])
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr  = Ea_train.std() if Ea_train.std() > 0 else 1e-8
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"Training normalization: Ea_mean={Ea_mean_tr:.15f}, Ea_std={Ea_std_tr:.15f}")
    if args.check_reference_split:
        if (len(train_idx), len(val_idx), len(test_idx)) != (2115, 117, 118):
            raise RuntimeError('Internal split differs from selected capacity study.')
        if not np.allclose([Ea_mean_tr, Ea_std_tr], [15.874364498173996, 5.95315679898283], rtol=0, atol=1e-9):
            raise RuntimeError('Training normalization differs from selected capacity study.')
    dataset.set_stats(Ea_mean_tr, Ea_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_int_ds = Subset(dataset, test_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch)
    test_int_loader = DataLoader(test_int_ds, batch_size=1, shuffle=False)
#Model construction
    model = GenerateTS(hidden_dim=args.hidden, gen_layers=args.gen_layers, rbf_dim=args.rbf_dim,
                       cutoff=args.cutoff, dropout=args.dropout).to(device)
    # Calling pretrained checkpoint, makes sure all information in chkpt is present
    if args.pretrained is not None:
        if not os.path.isfile(args.pretrained):
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {args.pretrained}"
            )
        print(f"Loading pretrained weights from: {args.pretrained}")
        try:
            checkpoint = torch.load(
                args.pretrained,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                args.pretrained,
                map_location=device
            )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        missing, unexpected = model.load_state_dict(
            state_dict,
            strict=True
        )
        print("Pretrained weights loaded.")
        if missing:
            print("Missing pretrained keys:")
            for k in missing:
                print(f"  {k}")
        if unexpected:
            print("Unexpected pretrained keys:")
            for k in unexpected:
                print(f"  {k}")
        if not missing and not unexpected:
            print("Checkpoint architecture matches Hydroform model exactly.")
    energy_params = list(model.energy_head.parameters())
    geom_params = [p for n, p in model.named_parameters() if not n.startswith('energy_head')]
    optimizer = Adam([
        {'params': geom_params,   'lr': args.lr,       'weight_decay': 1e-5},
        {'params': energy_params, 'lr': args.lr * 0.1, 'weight_decay': 1e-5},
    ])
    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(optimizer, max_lr=3e-4, steps_per_epoch=steps_per_epoch,
                           epochs=args.epochs, pct_start=0.1)

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.xyz_dir, exist_ok=True)
    pd.DataFrame([(dataset.data_list[i].rid, int(i), split) for split, ids in [("train",train_idx),("validation",val_idx),("test",test_idx)] for i in ids], columns=["rid","row_index","split"]).to_csv(os.path.join(args.outdir,"split_manifest.csv"),index=False)
    # Save the full configuration for reproduction and GitHub.
    config = vars(args).copy()
    config.update(midpoint='unbiased', alpha=0.5, energy_loss='Laplace NLL',
                  energy_warmup_epochs=60, geom_weight=0.75, dist_weight=0.05,
                  reactive_atom_weight=6.0, energy_dropout=0.30, attention_heads=4,
                  max_lr=3e-4, split_seed=0, weight_decay=1e-5,
                  rmsd_definition='Kabsch aligned Cartesian component RMSE (3N); mean over reactions',
                  Ea_mean=float(Ea_mean_tr), Ea_std=float(Ea_std_tr),
                  n_train=len(train_idx), n_val=len(val_idx), n_test_internal=len(test_idx),
                  torch_version=str(torch.__version__), device=str(device))
    with open(os.path.join(args.outdir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    train_losses, val_losses = [], []
    best_epoch = None
    best_val = float('inf')
    best_path = os.path.join(args.outdir, 'best_model.pt')
    if not args.eval_only:
        for epoch in range(1, args.epochs + 1):
            # First 60 epochs optimize geometry; afterwards train jointly.
            e_w = 0.0 if epoch <= 60 else args.energy_weight
            for p in geom_params:
                p.requires_grad_(True)
            for p in energy_params:
                p.requires_grad_(True)
            tl = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                                 e_w=e_w, reactive_atom_weight=6.0, dist_w=0.05,
                                 geom_ref_w=0.75, grad_clip=args.grad_clip)
            vl = validate_one_epoch(model, val_loader, device,
                                    e_w=e_w, reactive_atom_weight=6.0,
                                    dist_w=0.05, geom_ref_w=0.75)
            train_losses.append(float(tl))
            val_losses.append(float(vl))
            if epoch == 1 and not os.path.isfile(best_path):
                torch.save(model.state_dict(), best_path)
            # Compare validation losses only after the energy term is introduced.
            if (epoch > 60 or args.epochs <= 60) and vl < best_val and not math.isnan(vl):
                best_val = vl
                best_epoch = epoch
                torch.save(model.state_dict(), best_path)
            if epoch == 1 or epoch % 10 == 0:
                print(f"Epoch {epoch:03d} | Train Loss {tl:.4f} | Val Loss {vl:.4f} | Best {best_val:.4f} | e_w {e_w:.3f}")
        # Save learning curves before test evaluation, in case evaluation is interrupted.
        pd.DataFrame({'epoch': np.arange(1, len(train_losses)+1),
                      'train_loss': train_losses, 'val_loss': val_losses,
                      'energy_weight': [0.0 if e <= 60 else args.energy_weight
                                        for e in range(1, len(train_losses)+1)]
                      }).to_csv(os.path.join(args.outdir, 'training_history.csv'), index=False)
        if best_epoch is None:
            raise RuntimeError('No valid validation-selected checkpoint was obtained.')
        if os.path.isfile(best_path):
            try:
                sd = torch.load(best_path, map_location=device, weights_only=True)
                model.load_state_dict(sd)
            except TypeError:
                model.load_state_dict(torch.load(best_path, map_location=device))
        else:
            raise RuntimeError('Best checkpoint is missing.')
    else:
        # Evaluation-only mode does not train or invent a learning curve.
        torch.save(model.state_dict(), best_path)
        if args.history:
            history = pd.read_csv(args.history)
            train_losses = history['train_loss'].tolist()
            val_losses = history['val_loss'].tolist()
            shutil.copyfile(args.history, os.path.join(args.outdir, 'training_history.csv'))
    config.update(best_epoch=best_epoch, best_val_loss=best_val if best_epoch is not None else None)
    with open(os.path.join(args.outdir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    tr_r, tr_e, tr_r2 = evaluate(model, train_loader, device)
    id_val_r, id_val_e, id_val_r2 = evaluate(model, val_loader, device)
    model.eval()
    init_rmsd, unbiased_rmsd, alphas = [], [], []
    with torch.no_grad():
        for d in val_loader:
            d = d.to(device)
            x0, a = model.midpoint(d)
            init_rmsd.extend(kabsch_rmsds_batch(x0,d.true_ts_coords,d.batch))
            unbiased_rmsd.extend(kabsch_rmsds_batch(d.initial_ts_coords,d.true_ts_coords,d.batch))
            alphas.extend(a.flatten().cpu().tolist())
    summary = dict(mode="baseline", hidden=args.hidden, gen_layers=args.gen_layers, energy_weight=args.energy_weight, seed=args.seed, val_mae=id_val_e, val_rmsd=id_val_r, val_r2=id_val_r2,
                   initial_rmsd=float(np.mean(init_rmsd)), unbiased_rmsd=float(np.mean(unbiased_rmsd)),
                   alpha_mean=float(np.mean(alphas)), alpha_std=float(np.std(alphas)),
                   n_train=len(train_idx), n_val=len(val_idx), n_test=len(test_idx),
                   Ea_mean=float(Ea_mean_tr), Ea_std=float(Ea_std_tr))
    with open(os.path.join(args.outdir,'validation.json'),'w') as f: json.dump(summary,f,indent=2)
    print(summary)
    # Always test the validation-selected checkpoint; no test metrics enter training.
    ood_dataset = ReactionTSDataset(args.test_root, csv_name=args.test_csv, geom_dir=args.test_geom_dir,
                                    cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                    max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)

    if args.check_reference_split and len(ood_dataset) != 62:
        raise RuntimeError(f'Expected 62 external reactions, found {len(ood_dataset)}.')
    if not len(ood_dataset):
        raise RuntimeError('No external reactions available for evaluation.')
    pd.DataFrame({'rid': [d.rid for d in ood_dataset.data_list],
                  'row_index': np.arange(len(ood_dataset)), 'split': 'ood'}).to_csv(
        os.path.join(args.outdir, 'ood_split_manifest.csv'), index=False)
    ood_dataset.set_stats(Ea_mean_tr, Ea_std_tr)
    ood_loader = DataLoader(ood_dataset, batch_size=1, shuffle=False)
    combined_test = ConcatDataset([test_int_ds, ood_dataset])
    combined_loader = DataLoader(combined_test, batch_size=1, shuffle=False)
    test_int_r, test_int_e, test_int_r2, test_int_avg_ms, test_int_total_s, test_int_times = evaluate_with_timing(
        model, test_int_loader, device
    )
    test_int_rows = evaluate_with_details(
        model, test_int_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_internal_",
        per_sample_times=test_int_times,
        csv_path=os.path.join(args.outdir, "internal_test_per_reaction_metrics.csv")
    )
    ood_r, ood_e, ood_r2, ood_avg_ms, ood_total_s, ood_times = evaluate_with_timing(model, ood_loader, device)
    ood_rows = evaluate_with_details(
        model, ood_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_ood_",
        per_sample_times=ood_times,
        csv_path=os.path.join(args.outdir, "ood_per_reaction_metrics.csv")
    )
    comb_r, comb_e, comb_r2, comb_avg_ms, comb_total_s, comb_times = evaluate_with_timing(model, combined_loader, device)
    # Per-reaction data for scatter plots, error distributions and uncertainty plots.
    train_rows = evaluate_with_details(model, DataLoader(train_ds, batch_size=1, shuffle=False),
        device, csv_path=os.path.join(args.outdir, 'train_per_reaction_metrics.csv'))
    val_rows = evaluate_with_details(model, DataLoader(val_ds, batch_size=1, shuffle=False),
        device, csv_path=os.path.join(args.outdir, 'validation_per_reaction_metrics.csv'))
    internal_df = pd.DataFrame(test_int_rows).assign(split='internal')
    ood_df = pd.DataFrame(ood_rows).assign(split='ood')
    pd.concat([internal_df, ood_df], ignore_index=True).to_csv(
        os.path.join(args.outdir, 'combined_test_per_reaction_metrics.csv'), index=False)
    plot_arrays = {}
    for prefix, rows in [('train', train_rows), ('val', val_rows),
                         ('test_int', test_int_rows), ('ood', ood_rows),
                         ('test_combined', test_int_rows + ood_rows)]:
        frame = pd.DataFrame(rows)
        plot_arrays[prefix + '_rid'] = frame['rid'].astype(str).to_numpy(dtype=str)
        for key in ['rmsd_A_kabsch', 'E_pred_kcalmol', 'E_true_kcalmol',
                    'mae_kcalmol', 'initial_rmsd_A_kabsch', 'signed_error_kcalmol',
                    'laplace_b_kcalmol', 'pred_std_kcalmol', 'n_atoms']:
            plot_arrays[prefix + '_' + key] = frame[key].to_numpy()
    plot_arrays['test_int_times_s'] = np.asarray(test_int_times)
    plot_arrays['ood_times_s'] = np.asarray(ood_times)
    plot_arrays['test_combined_times_s'] = np.asarray(comb_times)
    # npz saving, used for graphs and plots
    np.savez(os.path.join(args.outdir, '0812_plots_data.npz'),
             train_losses = np.array(train_losses),
             val_losses = np.array(val_losses),
             train_rmsd = float(tr_r),
             train_mae = float(tr_e),
             train_r2 = float(tr_r2),
             id_val_rmsd = float(id_val_r),
             id_val_mae = float(id_val_e),
             id_val_r2 = float(id_val_r2),
             test_int_rmsd= float(test_int_r),
             test_int_mae = float(test_int_e),
             test_int_r2 = float(test_int_r2),
             test_int_avg_ms = float(test_int_avg_ms),
             test_int_total_s= float(test_int_total_s),
             ood_rmsd = float(ood_r),
             ood_mae = float(ood_e),
             ood_r2 = float(ood_r2),
             ood_avg_ms = float(ood_avg_ms),
             ood_total_s = float(ood_total_s),
             test_combined_rmsd = float(comb_r),
             test_combined_mae = float(comb_e),
             test_combined_r2 = float(comb_r2),
             test_combined_avg_ms = float(comb_avg_ms),
             test_combined_total_s= float(comb_total_s),
             Ea_mean_tr = float(Ea_mean_tr),
             Ea_std_tr = float(Ea_std_tr),
             pretrained = str(args.pretrained) if args.pretrained is not None else "scratch",
             n_train=len(train_idx), n_val=len(val_idx), n_test_internal=len(test_idx), n_test_ood=len(ood_dataset),
             best_epoch=-1 if best_epoch is None else best_epoch,
             **plot_arrays)
    shutil.copyfile(best_path, os.path.join(args.outdir, 'organometallics_best_model.pt'))
    shutil.copyfile(os.path.join(args.outdir, '0812_plots_data.npz'),
                    os.path.join(args.outdir, 'organometallics_data.npz'))
    final_metrics = dict(train=dict(rmsd=tr_r, mae=tr_e, r2=tr_r2, n=len(train_ds)),
        validation=dict(rmsd=id_val_r, mae=id_val_e, r2=id_val_r2, n=len(val_ds)),
        internal=dict(rmsd=test_int_r, mae=test_int_e, r2=test_int_r2, n=len(test_int_ds),
                      avg_ms=test_int_avg_ms, total_s=test_int_total_s),
        ood=dict(rmsd=ood_r, mae=ood_e, r2=ood_r2, n=len(ood_dataset),
                 avg_ms=ood_avg_ms, total_s=ood_total_s),
        combined=dict(rmsd=comb_r, mae=comb_e, r2=comb_r2, n=len(combined_test),
                      avg_ms=comb_avg_ms, total_s=comb_total_s))
    with open(os.path.join(args.outdir, 'test_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=2)
    config.update(n_test_ood=len(ood_dataset))
    with open(os.path.join(args.outdir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print(f"ID   Train RMSD (Kabsch): {tr_r:.4f} Å, MAE: {tr_e:.4f} kcal/mol, R²: {tr_r2:.4f}")
    print(f"ID   Val   RMSD (Kabsch): {id_val_r:.4f} Å, MAE: {id_val_e:.4f} kcal/mol, R²: {id_val_r2:.4f}")
    print(f"TEST (Internal 5%) RMSD (Kabsch): {test_int_r:.4f} Å, MAE: {test_int_e:.4f} kcal/mol, R²: {test_int_r2:.4f}")
    print(f"TEST (Internal) inference: avg {test_int_avg_ms:.2f} ms/sample, total {test_int_total_s:.2f} s for {len(test_int_rows)} samples")
    print(f"TEST (External OOD) RMSD (Kabsch): {ood_r:.4f} Å, MAE: {ood_e:.4f} kcal/mol, R²: {ood_r2:.4f}")
    print(f"TEST (OOD) inference: avg {ood_avg_ms:.2f} ms/sample, total {ood_total_s:.2f} s for {len(ood_rows)} samples")
    print(f"TEST (Combined Int+OOD) RMSD: {comb_r:.4f} Å, MAE: {comb_e:.4f} kcal/mol, R²: {comb_r2:.4f}")
    print(f"TEST (Combined) inference: avg {comb_avg_ms:.2f} ms/sample, total {comb_total_s:.2f} s for {len(test_int_rows)+len(ood_rows)} samples")
    if len(test_int_rows) == 0 and len(ood_rows) == 0:
        print("No test reactions evaluated (all skipped due to mismatches or missing files).")
    else:
        if len(test_int_rows) > 0:
            print("\nPer-reaction INTERNAL test metrics (Kabsch RMSD):")
            for r in test_int_rows:
                tms = r.get('inference_ms', float('nan'))
                print(f"RID {r['rid']:>12} | atoms {r['n_atoms']:>4} | RMSD {r['rmsd_A_kabsch']:.4f} Å | "
                      f"E_pred {r['E_pred_kcalmol']:.3f} | E_true {r['E_true_kcalmol']:.3f} | "
                      f"MAE {r['mae_kcalmol']:.3f} kcal/mol | infer {tms:.1f} ms")
        if len(ood_rows) > 0:
            print("\nPer-reaction OOD test metrics (Kabsch RMSD):")
            for r in ood_rows:
                tms = r.get('inference_ms', float('nan'))
                print(f"RID {r['rid']:>12} | atoms {r['n_atoms']:>4} | RMSD {r['rmsd_A_kabsch']:.4f} Å | "
                      f"E_pred {r['E_pred_kcalmol']:.3f} | E_true {r['E_true_kcalmol']:.3f} | "
                      f"MAE {r['mae_kcalmol']:.3f} kcal/mol | infer {tms:.1f} ms")
    if args.pretrained is None:
        print("Initialization: scratch")
    else:
        print(f"Initialization: pretrained from {args.pretrained}")
    print('Total runtime: %.2f s' % (time.time() - t_py_start))
