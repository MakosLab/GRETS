import time
import os
import math
import argparse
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

print('Starting')
t_py_start = time.time()
os.makedirs('1029_xyz', exist_ok=True)
os.makedirs('1029', exist_ok=True)

def _safe(x):
    """
    Replaces NaN and infinite values, if they arise, with finite values.
    Safegaurd only
    """
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

def cutoff_rbf(dist, cutoff, num_rbf, max_nbrs=0):
    """
    Constructs graph edges and RBF distance features
    """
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
    """
    Identifies bonded atom pairs using covalent radius distance thresholds.
    Determines bond break/form flags.
    """
    dist = torch.cdist(positions, positions)
    z = atomic_numbers.cpu().numpy().astype(int)
    r = torch.tensor([covalent_radii[zi] if zi < len(covalent_radii) else 0.77 for zi in z],
                     dtype=positions.dtype, device=positions.device)
    thresh = scale * (r[:, None] + r[None, :]) + extra
    mask = (dist > 0) & (dist <= thresh)
    return mask

def kabsch_align(P_ref: torch.Tensor, Q_pred: torch.Tensor):
    """
    Aligns structures to onew another using Kabsch algorithm
    """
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

def find_metal_index(z: torch.Tensor):
    """
    Identifies transition-metal(s) in molecule
    """
    z = z.detach().cpu().tolist()
    metal_ranges = [
        (21, 30),  
        (39, 48),  
        (57, 80),  
    ]
    for i, zi in enumerate(z):
        for lo, hi in metal_ranges:
            if lo <= zi <= hi:
                return i
    return None

def hydroform_alpha(dE_kcalmol: float) -> float:
    """
    Returns alpha values based on the reaction energy
    """
    a = 0.5 + 0.2 * math.tanh(dE_kcalmol / 15.0)
    return float(max(0.3, min(0.7, a)))

def hydroform_biased_midpoint(cr: torch.Tensor, cp: torch.Tensor, dE_kcalmol: float) -> torch.Tensor:
    """
    Created biased midpoint using alpha found above
    """
    alpha = hydroform_alpha(dE_kcalmol)
    return (1.0 - alpha) * cr + alpha * cp

class ReactionTSDataset(Dataset):
    """
    Dataset class for creating reaction graphs from .xyz files of reactant and product geometries.
    Creates full graphs.
    Contains: atom types, r-p displacement vector, RBF distance features, bond break/form flag
    """
    def __init__(self, root, csv_name='Hydroform_energies_kcal.csv', geom_dir='Hydroform_xyz',
                 cutoff=14.0, rbf_dim=32, max_nbrs=24, bond_scale=1.05, bond_extra=0.30,
                 strict_elements=True, verbose=True):
        csv_path = os.path.join(root, csv_name)
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path, dtype={'name': str})
        req = {'name', 'f_barr', 'en_react_kcalmol', 'en_prod_kcalmol'}
        missing = req - set(df.columns)
        if missing:
            raise ValueError(f"CSV {csv_path} missing columns: {missing}")
        Ea_vals = df['f_barr'].values 
        Er_vals = df['en_react_kcalmol'].values
        Ep_vals = df['en_prod_kcalmol'].values
        self.Ea_mean, self.Ea_std = Ea_vals.mean(), Ea_vals.std()
        dE_vals = Ep_vals - Er_vals
        self.dE_mean, self.dE_std = dE_vals.mean(), dE_vals.std()
        self.cutoff = float(cutoff)
        self.rbf_dim = int(rbf_dim)
        self.max_nbrs = int(max_nbrs) if max_nbrs is not None else 0
        self.bond_scale = float(bond_scale)
        self.bond_extra = float(bond_extra)
        self.data_list, self.raw_Ea = [], []
        for row in df.itertuples(index=False):
            rid = getattr(row, 'name')
            Ea = float(getattr(row, 'f_barr'))
            Er = float(getattr(row, 'en_react_kcalmol'))
            Ep = float(getattr(row, 'en_prod_kcalmol'))
            dE = Ep - Er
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
                if not (torch.sort(z_r).values.equal(torch.sort(z_p).values) and
                        torch.sort(z_r).values.equal(torch.sort(z_t).values)):
                    if verbose:
                        print(f"[SKIP] {rid}: element sets differ across R/P/TS")
                    continue
            cp, _ = kabsch_align(cr, cp)
            cts, _ = kabsch_align(cr, cts)
            c0 = hydroform_biased_midpoint(cr, cp, dE)
            delta_rp = cp - cr
            dist0 = torch.cdist(c0, c0)
            ei, ea = cutoff_rbf(dist0, cutoff=self.cutoff, num_rbf=self.rbf_dim, max_nbrs=self.max_nbrs)
            if ei.size(1) == 0:
                if verbose:
                    print(f"[SKIP] {rid}: no edges within cutoff")
                continue
            bond_r_full = pair_bond_mask(cr, z_r, scale=self.bond_scale, extra=self.bond_extra)
            bond_p_full = pair_bond_mask(cp, z_r, scale=self.bond_scale, extra=self.bond_extra)
            i, j = ei
            bond_r = bond_r_full[i, j]
            bond_p = bond_p_full[i, j]
            rc_break = (bond_r & ~bond_p).float().unsqueeze(1)
            rc_form  = (bond_p & ~bond_r).float().unsqueeze(1)
            edge_attr = torch.cat([ea, rc_break, rc_form], dim=1)
            data = Data(
                atom_types=z_r,
                initial_ts_coords=c0,
                delta_rp=delta_rp,
                edge_index=ei,
                edge_attr=edge_attr,
                true_ts_coords=cts,
                true_Ea_norm=torch.tensor((Ea - self.Ea_mean) / max(self.Ea_std, 1e-8), dtype=torch.float),
                true_dE_norm=torch.tensor((dE - self.dE_mean) / max(self.dE_std, 1e-8), dtype=torch.float),
            )
            data.edge_change = ((rc_break + rc_form).squeeze(1) > 0)
            data.num_nodes = z_r.size(0)
            data.Ea_mean, data.Ea_std = self.Ea_mean, self.Ea_std
            data.dE_mean, data.dE_std = self.dE_mean, self.dE_std
            data.rid = rid
            data._Ea, data._Er, data._Ep = Ea, Er, Ep
            self.data_list.append(data)
            self.raw_Ea.append(Ea)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def set_stats(self, Ea_mean, Ea_std, dE_mean, dE_std):
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        self.dE_mean, self.dE_std = float(dE_mean), float(dE_std if dE_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d._Ea - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            de_raw = d._Ep - d._Er
            d.true_dE_norm = torch.tensor((de_raw - self.dE_mean) / self.dE_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std

def kabsch_rmsds_batch(ts_pred, ts_true, batch):
    """
    Computes aligned RMSDs for a batch of predicted TSs
    """
    B = int(batch.max().item()) + 1
    out = []
    for g in range(B):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0: 
            continue
        _, r = kabsch_align(ts_true[idx], ts_pred[idx])
        out.append(r)
    return out

class EGNNMessage(nn.Module):
    """
    Equivariant message passing block.
    Updates atomic features and coordinates using pairwise geometric info.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2*hidden_dim + 1, hidden_dim),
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

    def forward(self, h, x, edge_index):
        r, c = edge_index
        diff = x[r] - x[c]
        dij = torch.linalg.norm(diff, dim=1, keepdim=True)
        m_ij = self.edge_mlp(torch.cat([h[r], h[c], dij], dim=1))
        step = self.coord_proj(m_ij)
        step = torch.tanh(step) * 0.05
        delta_x = torch.zeros_like(x)
        delta_x.index_add_(0, r, diff * step)
        agg = torch.zeros_like(h)
        agg.index_add_(0, r, m_ij)
        h_new = self.norm(h + self.node_mlp(agg))
        x_new = x + delta_x
        return h_new, x_new

class EGNNRefiner(nn.Module):
    """
    Refines initial TS geometry using EGNN coordinate updates
    """
    def __init__(self, hidden_dim=384, steps=12, rbf_dim=32, cutoff=14.0, dropout=0.10):
        super().__init__()
        self.steps = steps
        self.cutoff = cutoff
        self.rbf_dim = rbf_dim
        self.edge_lin = nn.Linear(rbf_dim+2, hidden_dim)
        self.blocks = nn.ModuleList([EGNNMessage(hidden_dim) for _ in range(steps)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, x, edge_index, static_flags):
        r, c = edge_index
        for blk in self.blocks:
            d = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True)
            d = torch.clamp(d, min=1e-6, max=self.cutoff + 5.0)
            centers = torch.linspace(0, self.cutoff, self.rbf_dim, device=x.device)
            w = torch.clamp(centers[1] - centers[0], min=1e-4)
            rbf = torch.exp(-((d - centers)**2)/(2*w*w))
            ea = self.edge_lin(torch.cat([rbf, static_flags], dim=1))
            h = h + 0.1 * (ea.mean(dim=0, keepdim=True).expand_as(h))
            h, x = blk(h, x, edge_index)
            x = torch.clamp(x, min=-50.0, max=50.0)
            h = self.dropout(h)
        return h, x

class GeneratorTransformerEGNN(nn.Module):
    """
    Generates an initial TS geometry from R/P features.
    Combines TransformerConv layers with EGNN coordinate update.
    """
    def __init__(self, hidden_dim=384, num_layers=12, rbf_dim=32, cutoff=14.0, dropout=0.10):
        super().__init__()
        self.rbf_dim, self.cutoff = rbf_dim, cutoff
        self.atom_emb = nn.Embedding(100, hidden_dim)
        self.delta_emb = nn.Linear(3, hidden_dim)
        self.edge_lin = nn.Linear(rbf_dim+2, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.egnn = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(TransformerConv(hidden_dim, hidden_dim, heads=4, concat=False, edge_dim=hidden_dim, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.egnn.append(EGNNMessage(hidden_dim))
        self.flow_mlp = nn.Sequential(nn.Linear(hidden_dim+3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3))

    def forward(self, atom_types, delta_rp, x0, edge_index, edge_attr):
        h = self.atom_emb(atom_types) + self.delta_emb(delta_rp)
        x = x0
        static_flags = edge_attr[:, -2:]
        ea = self.edge_lin(edge_attr)
        for conv, norm, egnn_blk in zip(self.convs, self.norms, self.egnn):
            h_res = conv(h, edge_index, ea)
            h = norm(h + h_res)
            h, x = egnn_blk(h, x, edge_index)
            x = torch.clamp(x, min=-50.0, max=50.0)
            r, c = edge_index
            d = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True)
            d = torch.clamp(d, min=1e-6, max=self.cutoff + 5.0)
            centers = torch.linspace(0, self.cutoff, self.rbf_dim, device=x.device)
            w = torch.clamp(centers[1] - centers[0], min=1e-4)
            rbf = torch.exp(-((d - centers)**2)/(2*w*w))
            ea = self.edge_lin(torch.cat([rbf, static_flags], dim=1))
        delta = self.flow_mlp(torch.cat([h, x], dim=-1))
        ts0 = x + delta
        ts0 = torch.clamp(ts0, min=-50.0, max=50.0)
        return h, ts0, static_flags

class EnergyHead(nn.Module):
    """
    Predicts normalized activation barrier from refined TS geometry and graph feature.
    """
    def __init__(self, hidden_dim=384, rbf_dim=32, dropout=0.30):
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
            rbf_re.append(re); rbf_nr.append(nr); react_fracs.append(frac)
            num_atoms.append(torch.tensor([[ (batch==g).sum().item() ]], device=d.device, dtype=torch.float))
        rbf_re = torch.cat(rbf_re, dim=0)
        rbf_nr = torch.cat(rbf_nr, dim=0)
        react_fracs = torch.cat(react_fracs,  dim=0)
        n_atoms = torch.cat(num_atoms, dim=0)
        n_atoms = torch.nan_to_num((n_atoms - n_atoms.mean()) / (n_atoms.std(unbiased=False) + 1e-8))
        react_fracs = torch.nan_to_num((react_fracs - react_fracs.mean()) / (react_fracs.std(unbiased=False) + 1e-8))
        dist_feat = torch.cat([rbf_re, rbf_nr, react_fracs, n_atoms], dim=1)
        dist_feat = self.dist_proj(dist_feat)
        z = torch.cat([node_feat, dist_feat], dim=1)
        z = self.pre_norm(z)
        z = self.feat(z)
        mu = self.mu_head(z).squeeze(-1)
        logb = torch.clamp(self.logb_head(z).squeeze(-1), min=-3.0, max=2.3)
        return mu, logb

class GenerateRefineTS(nn.Module):
    """
    Full model put together from above individual components.
    """
    def __init__(self, hidden_dim=384, gen_layers=12, rbf_dim=32, cutoff=14.0, refine_steps=12, dropout=0.10):
        super().__init__()
        self.gen = GeneratorTransformerEGNN(hidden_dim=hidden_dim, num_layers=gen_layers, rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout)
        self.refiner = EGNNRefiner(hidden_dim=hidden_dim, steps=refine_steps, rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout)
        self.energy_head = EnergyHead(hidden_dim=hidden_dim, rbf_dim=rbf_dim, dropout=0.30)

    def forward(self, data):
        h, ts0, static_flags = self.gen(data.atom_types, data.delta_rp, data.initial_ts_coords, data.edge_index, data.edge_attr)
        h_ref, tsK = self.refiner(h, ts0, data.edge_index, static_flags)
        mu, logb = self.energy_head(h_ref, tsK, data.edge_index, static_flags, data.batch, cutoff=self.gen.cutoff)
        return ts0, tsK, (mu, logb)

def laplace_nll(mu, logb, target):
    """
    Computes Laplace negative log likelihood loss for barrier prediction
    """
    return _safe((torch.exp(-logb) * torch.abs(target - mu) + logb).mean())

def train_one_epoch(model, loader, optimizer, scheduler, device, aux_w=0.1, e_w=0.10,
                    reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0):
    """
    Model training component
    """
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, tsK, E_out = model(data)
        E_mu, E_logb = E_out
        edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
        r, c = data.edge_index
        reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True)
            reactive_nodes.index_fill_(0, c[edge_change], True)
        w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
        coord_err = (tsK - data.true_ts_coords)**2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
        pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1)
        true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
        loss = geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e
        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, aux_w=0.1, e_w=0.10,
                       reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75):
                       """
                       Evaluates evalidation loss for one epoch without updating weights
                       """
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, tsK, E_out = model(data)
            E_mu, E_logb = E_out
            edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
            r, c = data.edge_index
            reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True)
                reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
            coord_err = (tsK - data.true_ts_coords)**2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
            pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1)
            true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
            total_loss += float((geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e).detach().cpu())
    return total_loss / max(1, len(loader))

def evaluate(model, loader, device):
    """
    Evaluates model performance using RMSD, MAE, and R^2.
    """
    model.eval()
    rmsds, maes = [], []
    preds, trues = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            _, tsK, E_out = model(data)
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(tsK, data.true_ts_coords, data.batch))
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist())
            preds.extend(E_p.tolist()); trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan')
    mae_avg  = float(np.mean(maes))  if maes  else float('nan')
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    return rmsd_avg, mae_avg, r2

def evaluate_with_timing(model, loader, device):
    """
    Evaluate model accuracy and inference time
    """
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
            _, tsK, E_out = model(data)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0))
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(tsK, data.true_ts_coords, data.batch))
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist())
            preds.extend(E_p.tolist()); trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan')
    mae_avg  = float(np.mean(maes))  if maes  else float('nan')
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    avg_ms = 1000.0 * (np.mean(times) if times else float('nan'))
    total_s = float(np.sum(times)) if times else float('nan')
    return rmsd_avg, mae_avg, r2, avg_ms, total_s, times

def evaluate_with_details(model, loader, device, save_xyz_prefix=None, per_sample_times=None, csv_path=None):
    """
    Saves evaluation details to .csv
    """
    model.eval()
    rows = []
    t_iter = iter(per_sample_times) if per_sample_times is not None else None
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            _, tsK, E_out = model(data)
            E_mu, _ = E_out
            rid = data.rid if isinstance(data.rid, str) else data.rid[0]
            n_atoms = int(data.true_ts_coords.shape[0])
            _, rmsd = kabsch_align(data.true_ts_coords, tsK)
            E_pred = float((E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            E_true = float((data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            mae = abs(E_true - E_pred)
            row = {
                "rid": rid,
                "n_atoms": n_atoms,
                "rmsd_A_kabsch": rmsd,
                "E_pred_kcalmol": E_pred,
                "E_true_kcalmol": E_true,
                "mae_kcalmol": mae
            }
            if t_iter is not None:
                row["inference_ms"] = 1000.0 * next(t_iter)
            rows.append(row)
            if save_xyz_prefix is not None:
                nums = data.atom_types.cpu().numpy()
                coords = tsK.cpu().numpy()
                atoms = Atoms(numbers=nums, positions=coords)
                write(f"{save_xyz_prefix}{rid}.xyz", atoms)
    if csv_path is not None:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    return rows

def save_all_xyz(m, loader, device, prefix="1029_xyz/ts_"):
    """
    Saves all predicted TSs as .xyz files.
    """
    m.eval()
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            _, tsK, _ = m(d)
            nums = d.atom_types.cpu().numpy()
            coords = tsK.cpu().numpy()
            rid = d.rid
            atoms = Atoms(numbers=nums, positions=coords)
            write(f"{prefix}{rid}.xyz", atoms)

if __name__ == '__main__':
    """
    Executes model training, validation, and testing
    """
    parser = argparse.ArgumentParser()
    # Arguments that can be modified in submission script
    parser.add_argument('--root',  type=str,   default='Hydroform_data')
    parser.add_argument('--csv',   type=str,   default='Hydroform_energies_kcal.csv')
    parser.add_argument('--geom_dir', type=str, default='Hydroform_xyz')
    parser.add_argument('--test_root', type=str, default='Hydroform_data')
    parser.add_argument('--test_csv',  type=str, default='Hydroform_test_energies.csv')
    parser.add_argument('--test_geom_dir', type=str, default='Hydroform_test_xyz')
    parser.add_argument('--batch', type=int,   default=12)
    parser.add_argument('--epochs',type=int,   default=500)
    parser.add_argument('--lr',    type=float, default=1e-4)
    parser.add_argument('--hidden',type=int,   default=384)
    parser.add_argument('--gen_layers', type=int, default=12)
    parser.add_argument('--refine_steps', type=int, default=12)
    parser.add_argument('--cutoff', type=float, default=14.0)
    parser.add_argument('--rbf_dim', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--aux_w_init', type=float, default=0.2)
    parser.add_argument('--outdir', type=str, default='1029')
    parser.add_argument('--xyz_dir', type=str, default='1029_xyz')
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--max_nbrs', type=int, default=24)
    parser.add_argument('--bond_scale', type=float, default=1.05)
    parser.add_argument('--bond_extra', type=float, default=0.30)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Loads dataset
    dataset = ReactionTSDataset(args.root, csv_name=args.csv, geom_dir=args.geom_dir,
                                cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)
    Ea_vals = np.array(dataset.raw_Ea)
    Ea_bins = pd.qcut(Ea_vals, q=10, labels=False, duplicates='drop')
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
    train_idx, hold_idx = next(sss1.split(np.zeros(len(Ea_bins)), Ea_bins))
    hold_bins = Ea_bins[hold_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=0)
    val_rel_idx, test_rel_idx = next(sss2.split(np.zeros(len(hold_bins)), hold_bins))
    val_idx  = np.array(hold_idx)[val_rel_idx]
    test_idx = np.array(hold_idx)[test_rel_idx]
    Ea_train = np.array([dataset.data_list[i]._Ea for i in train_idx])
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr  = Ea_train.std() if Ea_train.std() > 0 else 1e-8
    dE_train = np.array([dataset.data_list[i]._Ep - dataset.data_list[i]._Er for i in train_idx], dtype=float)
    dE_mean_tr = float(dE_train.mean())
    dE_std_tr  = float(dE_train.std() if dE_train.std() > 0 else 1e-8)
    dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_int_ds = Subset(dataset, test_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch)
    test_int_loader = DataLoader(test_int_ds, batch_size=1, shuffle=False)
    # Loads external dataset
    ood_dataset = ReactionTSDataset(args.test_root, csv_name=args.test_csv, geom_dir=args.test_geom_dir,
                                    cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                    max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)
    ood_dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    ood_loader = DataLoader(ood_dataset, batch_size=1, shuffle=False)
    combined_test = ConcatDataset([test_int_ds, ood_dataset])
    combined_loader = DataLoader(combined_test, batch_size=1, shuffle=False)
    # Initialize model
    model = GenerateRefineTS(hidden_dim=args.hidden, gen_layers=args.gen_layers, rbf_dim=args.rbf_dim,
                             cutoff=args.cutoff, refine_steps=args.refine_steps, dropout=args.dropout).to(device)
    energy_params = list(model.energy_head.parameters())
    geom_params = [p for n, p in model.named_parameters() if not n.startswith('energy_head')]
    optimizer = Adam([
        {'params': geom_params,   'lr': args.lr,       'weight_decay': 1e-5},
        {'params': energy_params, 'lr': args.lr * 0.1, 'weight_decay': 1e-5},
    ])
    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(optimizer, max_lr=3e-4, steps_per_epoch=steps_per_epoch,
                           epochs=args.epochs, pct_start=0.1)
    # makes folders for evaluation .csvs and predicted TS .xyz
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.xyz_dir, exist_ok=True)
    train_losses, val_losses = [], []
    best_val = float('inf')
    best_path = os.path.join(args.outdir, 'best_model.pt')
    for epoch in range(1, args.epochs + 1): #main training loop
        aux_w = args.aux_w_init if epoch <= 30 else 0.0
        e_w   = 0.0 if epoch <= 60 else 0.10
        for p in geom_params:   p.requires_grad_(True)
        for p in energy_params: p.requires_grad_(True)
        tl = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                             aux_w=aux_w, e_w=e_w, reactive_atom_weight=6.0, dist_w=0.05,
                             geom_ref_w=0.75, grad_clip=args.grad_clip)
        vl = validate_one_epoch(model, val_loader, device,
                                aux_w=aux_w, e_w=e_w, reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75)
        train_losses.append(float(tl))
        val_losses.append(float(vl))
        if epoch == 1 and not os.path.isfile(best_path):
            torch.save(model.state_dict(), best_path)
        if vl < best_val and not math.isnan(vl):
            best_val = vl
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train Loss {tl:.4f} | Val Loss {vl:.4f} | Best {best_val:.4f} | e_w {e_w:.3f}")
    if os.path.isfile(best_path):
        try:
            sd = torch.load(best_path, map_location=device, weights_only=True)
            model.load_state_dict(sd)
        except TypeError:
            model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        print("Warning: no best checkpoint saved; using final weights.")
    tr_r, tr_e, tr_r2 = evaluate(model, train_loader, device)
    id_val_r, id_val_e, id_val_r2 = evaluate(model, val_loader, device)
    #internal test set evaluation metrics and .xyz
    test_int_r, test_int_e, test_int_r2, test_int_avg_ms, test_int_total_s, test_int_times = evaluate_with_timing(model, test_int_loader, device)
    test_int_rows = evaluate_with_details(
        model, test_int_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_internal_",
        per_sample_times=test_int_times,
        csv_path=os.path.join(args.outdir, "internal_test_per_reaction_metrics.csv")
    )
    #external test set evaluation metrics and .xyz
    ood_r, ood_e, ood_r2, ood_avg_ms, ood_total_s, ood_times = evaluate_with_timing(model, ood_loader, device)
    ood_rows = evaluate_with_details(
        model, ood_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_ood_",
        per_sample_times=ood_times,
        csv_path=os.path.join(args.outdir, "ood_per_reaction_metrics.csv")
    )
    comb_r, comb_e, comb_r2, comb_avg_ms, comb_total_s, comb_times = evaluate_with_timing(model, combined_loader, device)
    np.savez(os.path.join(args.outdir, '1029_plots_data.npz'),
             train_losses = np.array(train_losses),
             val_losses   = np.array(val_losses),
             train_rmsd   = float(tr_r),
             train_mae    = float(tr_e),
             train_r2     = float(tr_r2),
             id_val_rmsd  = float(id_val_r),
             id_val_mae   = float(id_val_e),
             id_val_r2    = float(id_val_r2),
             test_int_rmsd= float(test_int_r),
             test_int_mae = float(test_int_e),
             test_int_r2  = float(test_int_r2),
             test_int_avg_ms = float(test_int_avg_ms),
             test_int_total_s= float(test_int_total_s),
             ood_rmsd     = float(ood_r),
             ood_mae      = float(ood_e),
             ood_r2       = float(ood_r2),
             ood_avg_ms   = float(ood_avg_ms),
             ood_total_s  = float(ood_total_s),
             test_combined_rmsd = float(comb_r),
             test_combined_mae  = float(comb_e),
             test_combined_r2   = float(comb_r2),
             test_combined_avg_ms = float(comb_avg_ms),
             test_combined_total_s= float(comb_total_s),
             Ea_mean_tr   = float(Ea_mean_tr),
             Ea_std_tr    = float(Ea_std_tr),
             dE_mean_tr = float(dE_mean_tr),
             dE_std_tr  = float(dE_std_tr),
             n_train=len(train_idx), n_val=len(val_idx), n_test_internal=len(test_idx), n_test_ood=len(ood_dataset))
    # Prints metrics in output file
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
    print('Total runtime: %.2f s' % (time.time() - t_py_start))
