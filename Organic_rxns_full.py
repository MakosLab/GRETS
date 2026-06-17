import time, os, math, argparse, contextlib
import torch, torch.nn as nn, torch.nn.functional as F
import pandas as pd, numpy as np
from ase import Atoms
from ase.io import read, write
from torch.utils.data import Dataset, Subset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.model_selection import StratifiedShuffleSplit

print("Starting")
t_py_start = time.time()

def _safe(x):
    """
    Replaces NaN and infinite values, if they arise, with finite values.
    Safegaurd only
    """
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

def cutoff_rbf(dist, cutoff=10.0, num_rbf=16):
    """
    Constructs graph edges and RBF distance features
    """
    centers = torch.linspace(0, cutoff, num_rbf, device=dist.device)
    w = centers[1] - centers[0]
    mask = (dist > 0) & (dist <= cutoff)
    i, j = mask.nonzero(as_tuple=True)
    d = dist[i, j].unsqueeze(1)
    rbf = torch.exp(-((d - centers) ** 2) / (2 * w * w))
    return torch.stack([i, j], dim=0), rbf

def pairwise_rank_loss(mu, y, margin=0.25, max_pairs=8192, hard_frac=0.5, tie_eps=0.05):
    """
    Computes pairwise ranking loss for activation barrier prediction
    """
    B = mu.shape[0]
    if B < 2:
        return mu.sum() * 0.0
    idx = torch.combinations(torch.arange(B, device=mu.device), r=2)
    if idx.numel() == 0:
        return mu.sum() * 0.0
    i, j = idx[:, 0], idx[:, 1]
    yi, yj = y[i], y[j]
    mui, muj = mu[i], mu[j]
    keep = (yi - yj).abs() > tie_eps
    if not keep.any():
        return mu.sum() * 0.0
    i, j = i[keep], j[keep]
    yi, yj = yi[keep], yj[keep]
    mui, muj = mui[keep], muj[keep]
    sgn = torch.sign(yi - yj)
    viol = F.relu(margin - sgn * (mui - muj))
    P = viol.numel()
    if P <= max_pairs:
        return viol.mean()
    k_hard = int(hard_frac * max_pairs)
    k_rand = max_pairs - k_hard
    hard_idx = torch.topk(viol, k_hard, largest=True).indices if k_hard > 0 else torch.tensor([], device=mu.device, dtype=torch.long)
    rand_idx = torch.randint(0, P, (k_rand,), device=mu.device) if k_rand > 0 else torch.tensor([], device=mu.device, dtype=torch.long)
    sel = torch.cat([hard_idx, rand_idx], dim=0)
    return viol[sel].mean()

def _center(X):
    """
    Center atomic coordinates at centroid.
    """
    return X - X.mean(dim=0, keepdim=True)

def _kabsch_rot(P, Q):
    """
    Computes Kabsch rotation matrix between centered structures
    """
    C = torch.matmul(P.t(), Q)
    V, S, Wt = torch.linalg.svd(C)
    d = torch.sign(torch.linalg.det(torch.matmul(V, Wt)))
    D = torch.diag(torch.tensor([1.0, 1.0, d], device=P.device, dtype=P.dtype))
    return V @ D @ Wt

def kabsch_align_and_rmsd(pred, true):
    """
    Aligns reference and predicted TSs to calculate RMSD
    """
    P, Q = _center(pred), _center(true)
    R = _kabsch_rot(P, Q)
    P_rot = P @ R
    mse = ((P_rot - Q) ** 2).mean()
    return float(torch.sqrt(mse).item())

@contextlib.contextmanager
def _cuda_sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
    yield
    if torch.cuda.is_available(): torch.cuda.synchronize()

class ReactionTSDataset(Dataset):
    """
    Dataset class for creating reaction graphs from .xyz files of reactant and product geometries.
    Creates full graphs.
    Contains: atom types, r-p displacement vector, RBF distance features, bond break/form flag, normalized rxn energies
    """
    def __init__(self, root, csv_name="Transition1x_energies.csv", geom_dir="geometries",
                 bond_thresh=1.6, edge_cutoff=8.0, edge_rbf_dim=16,
                 use_biased_midpoint=False, w_low=0.3, w_high=0.7, dE_close=2.0,
                 augment_reverse=False):
        self.root, self.geom_dir = root, geom_dir
        self.edge_cutoff, self.edge_rbf_dim = float(edge_cutoff), int(edge_rbf_dim)
        self.use_biased_midpoint = use_biased_midpoint
        self.w_low, self.w_high, self.dE_close = float(w_low), float(w_high), float(dE_close)
        df = pd.read_csv(os.path.join(root, csv_name), dtype={"reaction_number": str})
        df = df[df["activation_energy_kcal"] < 180.0].copy()
        Ea_vals = df["activation_energy_kcal"].values
        Er_vals = df["reactant_energy_kcal"].values
        Ep_vals = df["product_energy_kcal"].values
        self.Ea_mean, self.Ea_std = Ea_vals.mean(), Ea_vals.std() if Ea_vals.std() > 0 else 1e-8
        dE_vals = Ep_vals - Er_vals
        self.dE_mean, self.dE_std = dE_vals.mean(), dE_vals.std() if dE_vals.std() > 0 else 1e-8
        self.data_list, self.raw_Ea = [], []
        def make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=True):
            dE = Ep - Er
            if self.use_biased_midpoint:
                if abs(dE) <= self.dE_close: w = 0.5
                else: w = (self.w_low if dE < 0 else self.w_high)
            else:
                w = 0.5
            if forward: # R to P
                c0 = (1.0 - w) * cr + w * cp
                delta_rp = cp - cr
                group = "fwd"
                Ea_use, dE_use = Ea, dE
                rid_use = f"{rid}"
            else: # P to R
                c0 = (1.0 - w) * cp + w * cr
                delta_rp = cr - cp
                group = "rev"
                Ea_use = Ea - dE
                dE_use = -dE
                rid_use = f"{rid}_rev"
            ei, ea = cutoff_rbf(torch.cdist(c0, c0), cutoff=self.edge_cutoff, num_rbf=self.edge_rbf_dim)
            dist_r = torch.cdist(cr, cr)
            dist_p = torch.cdist(cp, cp)
            i, j = ei
            bond_r = (dist_r[i, j] < bond_thresh)
            bond_p = (dist_p[i, j] < bond_thresh)
            rc_break = (bond_r & ~bond_p).float().unsqueeze(1)
            rc_form  = (bond_p & ~bond_r).float().unsqueeze(1)
            edge_attr = torch.cat([ea, rc_break, rc_form], dim=1)
            d = Data(
                atom_types=z,
                initial_ts_coords=c0,
                delta_rp=delta_rp,
                edge_index=ei,
                edge_attr=edge_attr,
                true_ts_coords=cts,
                true_Ea_norm=torch.tensor((Ea_use - self.Ea_mean) / self.Ea_std, dtype=torch.float),
                true_dE_norm=torch.tensor((dE_use - self.dE_mean) / self.dE_std, dtype=torch.float),
            )
            d.posR, d.posP = cr, cp
            d.edge_change = ((rc_break + rc_form).squeeze(1) > 0)
            d.num_nodes = z.size(0)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std
            d.rid = rid_use
            d.group = group
            d.Ea_raw, d.Er_raw, d.Ep_raw = float(Ea_use), float(Er), float(Ep)
            return d, Ea_use
        for row in df.itertuples(index=False):
            rid = row.reaction_number
            Ea, Er, Ep = float(row.activation_energy_kcal), float(row.reactant_energy_kcal), float(row.product_energy_kcal)
            try:
                r_atoms  = read(os.path.join(self.root, self.geom_dir, f"r{rid}.xyz"))
                p_atoms  = read(os.path.join(self.root, self.geom_dir, f"p{rid}.xyz"))
                ts_atoms = read(os.path.join(self.root, self.geom_dir, f"ts{rid}.xyz"))
            except FileNotFoundError:
                continue
            cr  = torch.tensor(r_atoms.get_positions(), dtype=torch.float)
            cp  = torch.tensor(p_atoms.get_positions(), dtype=torch.float)
            cts = torch.tensor(ts_atoms.get_positions(), dtype=torch.float)
            z   = torch.tensor(r_atoms.get_atomic_numbers(), dtype=torch.long)
            d_fwd, Ea_fwd = make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=True)
            self.data_list.append(d_fwd); self.raw_Ea.append(Ea_fwd)
            if augment_reverse:
                d_rev, Ea_rev = make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=False)
                self.data_list.append(d_rev); self.raw_Ea.append(Ea_rev)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def set_stats(self, Ea_mean, Ea_std, dE_mean, dE_std):
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        self.dE_mean, self.dE_std = float(dE_mean), float(dE_std if dE_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d.Ea_raw - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            de_raw = d.Ep_raw - d.Er_raw
            if d.group == "rev": de_raw = -de_raw
            d.true_dE_norm = torch.tensor((de_raw - self.dE_mean) / self.dE_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std

class EGNNMessage(nn.Module):
    """
    Equivariant message passing block.
    Updates atomic features and coordinates using pairwise geometric info.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2*hidden_dim + 1, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.coord_proj = nn.Linear(hidden_dim, 1)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, x, edge_index):
        r, c = edge_index
        diff = x[r] - x[c]
        dij = torch.linalg.norm(diff, dim=1, keepdim=True)
        m_ij = self.edge_mlp(torch.cat([h[r], h[c], dij], dim=1))
        step = torch.tanh(self.coord_proj(m_ij)) * 0.05
        delta_x = torch.zeros_like(x); delta_x.index_add_(0, r, diff * step)
        agg = torch.zeros_like(h); agg.index_add_(0, r, m_ij)
        h_new = self.norm(h + self.node_mlp(agg))
        x_new = x + delta_x
        return h_new, x_new

class EGNNRefiner(nn.Module):
    """
    Refines initial TS geometry using EGNN coordinate updates
    """
    def __init__(self, hidden_dim=256, steps=3, rbf_dim=16, cutoff=10.0, dropout=0.1):
        super().__init__()
        self.steps, self.cutoff, self.rbf_dim = steps, cutoff, rbf_dim
        self.edge_lin = nn.Linear(rbf_dim+2, hidden_dim)
        self.blocks = nn.ModuleList([EGNNMessage(hidden_dim) for _ in range(steps)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, x, edge_index, static_flags):
        r, c = edge_index
        for blk in self.blocks:
            d = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True).clamp(1e-6, self.cutoff+5.0)
            centers = torch.linspace(0, self.cutoff, self.rbf_dim, device=x.device)
            w = (centers[1] - centers[0]).clamp(min=1e-4)
            rbf = torch.exp(-((d - centers)**2)/(2*w*w))
            ea = self.edge_lin(torch.cat([rbf, static_flags], dim=1))
            h = h + 0.1 * ea.mean(dim=0, keepdim=True).expand_as(h)
            h, x = blk(h, x, edge_index)
            x = x.clamp(-50.0, 50.0); h = self.dropout(h)
        return h, x

class GeneratorTransformerEGNN(nn.Module):
    """
    Generates an initial TS geometry from R/P features.
    Combines TransformerConv layers with EGNN coordinate update.
    """
    def __init__(self, hidden_dim=256, num_layers=6, rbf_dim=16, cutoff=10.0, dropout=0.1):
        super().__init__()
        self.rbf_dim, self.cutoff = rbf_dim, cutoff
        self.atom_emb  = nn.Embedding(100, hidden_dim)
        self.delta_emb = nn.Linear(3, hidden_dim)
        self.edge_lin  = nn.Linear(rbf_dim+2, hidden_dim)
        self.convs, self.norms, self.egnn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(TransformerConv(hidden_dim, hidden_dim, heads=4, concat=False, edge_dim=hidden_dim, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.egnn.append(EGNNMessage(hidden_dim))
        self.flow_mlp  = nn.Sequential(nn.Linear(hidden_dim+3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3))

    def forward(self, atom_types, delta_rp, x0, edge_index, edge_attr):
        h = self.atom_emb(atom_types) + self.delta_emb(delta_rp)
        x = x0
        static_flags = edge_attr[:, -2:]
        ea = self.edge_lin(edge_attr)
        for conv, norm, egnn_blk in zip(self.convs, self.norms, self.egnn):
            h_res = conv(h, edge_index, ea); h = norm(h + h_res)
            h, x = egnn_blk(h, x, edge_index); x = x.clamp(-50.0, 50.0)
            r, c = edge_index
            d = torch.linalg.norm(x[r] - x[c], dim=1, keepdim=True).clamp(1e-6, self.cutoff+5.0)
            centers = torch.linspace(0, self.cutoff, self.rbf_dim, device=x.device)
            w = (centers[1]-centers[0]).clamp(min=1e-4)
            rbf = torch.exp(-((d - centers)**2)/(2*w*w))
            ea = self.edge_lin(torch.cat([rbf, static_flags], dim=1))
        delta = self.flow_mlp(torch.cat([h, x], dim=-1))
        ts0 = (x + delta).clamp(-50.0, 50.0)
        return h, ts0, static_flags

class EnergyGNN(nn.Module):
    """
    Geometry aware GNN for normalized activation barrier prediction
    Uses refined TS, bond break/form flags, rxn energy, delta r-p
    """
    def __init__(self, hidden_dim=256, rbf_dim=32, cutoff=10.0, layers=4,
                 dropout=0.3, logsig_min=-2.0, logsig_max=0.7,
                 edge_drop=0.15, msg_drop=0.10,
                 delta_rbf_dim=16, delta_cutoff=3.0):
        super().__init__()
        self.hidden_dim, self.rbf_dim, self.cutoff = hidden_dim, rbf_dim, cutoff
        self.delta_rbf_dim, self.delta_cutoff = int(delta_rbf_dim), float(delta_cutoff)
        self.logsig_min, self.logsig_max = float(logsig_min), float(logsig_max)
        self.edge_drop = float(edge_drop); self.msg_drop = nn.Dropout(float(msg_drop))
        self.node_in = nn.Sequential(nn.Linear(hidden_dim + 1 + 1 + 1, hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.edge_mlp = nn.Sequential(
            nn.Linear(rbf_dim + 2 + self.delta_rbf_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        )
        self.layers = nn.ModuleList([
            nn.ModuleDict(dict(
                msg = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)),
                upd = nn.GRUCell(hidden_dim, hidden_dim)
            )) for _ in range(layers)
        ])
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.sigma_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.SiLU(), nn.Linear(hidden_dim//2, 1))

    def _rbf(self, d, cutoff, dim):
        centers = torch.linspace(0, cutoff, dim, device=d.device)
        w = torch.clamp(centers[1] - centers[0], min=1e-4)
        return torch.exp(-((d - centers) ** 2) / (2 * w * w))

    def forward(self, h_TS, x_TS, edge_index, static_flags, dE_feat, batch,
                cutoff=None, delta_rp=None, posR=None, posP=None):
        if cutoff is None: cutoff = self.cutoff
        r, c = edge_index
        dTS = torch.linalg.norm(x_TS[r] - x_TS[c], dim=1, keepdim=True).clamp(1e-6, cutoff+5.0)
        rbf_TS = self._rbf(dTS, cutoff, self.rbf_dim)
        if (posR is not None) and (posP is not None):
            dR = torch.linalg.norm(posR[r] - posR[c], dim=1, keepdim=True)
            dP = torch.linalg.norm(posP[r] - posP[c], dim=1, keepdim=True)
            delta_d = (dP - dR).abs()
            rbf_D = self._rbf(delta_d, self.delta_cutoff, self.delta_rbf_dim)
        else:
            rbf_D = torch.zeros((r.size(0), self.delta_rbf_dim), device=x_TS.device)
        e = self.edge_mlp(torch.cat([rbf_TS, static_flags, rbf_D], dim=1))
        if self.training and self.edge_drop > 0.0 and e.size(0) > 0:
            keep = torch.rand(e.size(0), device=e.device) > self.edge_drop
            r, c, e, static_flags = r[keep], c[keep], e[keep], static_flags[keep]
        react_mask = (static_flags.sum(1) > 0) if static_flags.numel() > 0 else torch.zeros(0, dtype=torch.bool, device=x_TS.device)
        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        rr = torch.zeros(B, device=x_TS.device)
        if r.numel() > 0:
            for g in range(B):
                m = (batch[r] == g)
                if m.any(): rr[g] = react_mask[m].float().mean()
        rr_node = rr[batch].unsqueeze(1)
        dE_node = dE_feat[batch]
        if delta_rp is None:
            drp = torch.zeros((h_TS.size(0), 1), device=h_TS.device)
        else:
            drp = torch.linalg.norm(delta_rp, dim=1, keepdim=True)
        drp = torch.tanh(drp / 2.0)
        x = self.node_in(torch.cat([h_TS, dE_node, rr_node, drp], dim=1))
        for lyr in self.layers:
            if r.numel() > 0:
                m_ij = lyr["msg"](torch.cat([x[r], e], dim=1))
                m_ij = self.msg_drop(m_ij)
                agg = torch.zeros_like(x); agg.index_add_(0, r, m_ij)
            else:
                agg = torch.zeros_like(x)
            x = lyr["upd"](agg, x)
        g = global_mean_pool(x, batch)
        mu = self.readout(g).squeeze(-1)
        log_sigma = self.sigma_head(g).squeeze(-1).clamp(self.logsig_min, self.logsig_max)
        return mu, log_sigma

class GenerateRefineTS(nn.Module):
    """
    Full model put together from above individual components.
    """
    def __init__(self, hidden_dim=256, gen_layers=6, rbf_dim=16, cutoff=10.0, refine_steps=3, dropout=0.1,
                 logsig_min=-2.0, logsig_max=0.7):
        super().__init__()
        self.gen = GeneratorTransformerEGNN(hidden_dim=hidden_dim, num_layers=gen_layers, rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout)
        self.refiner = EGNNRefiner(hidden_dim=hidden_dim, steps=refine_steps, rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout)
        self.energy_head = EnergyGNN(hidden_dim=hidden_dim, rbf_dim=32, cutoff=cutoff, layers=4,
                                     dropout=0.3, logsig_min=logsig_min, logsig_max=logsig_max,
                                     edge_drop=0.15, msg_drop=0.10, delta_rbf_dim=16, delta_cutoff=3.0)

    def forward(self, data):
        h, ts0, static_flags = self.gen(data.atom_types, data.delta_rp, data.initial_ts_coords, data.edge_index, data.edge_attr)
        h_ref, tsK = self.refiner(h, ts0, data.edge_index, static_flags)
        dE_feat = data.true_dE_norm.unsqueeze(1)
        mu, log_sigma = self.energy_head(h_ref, tsK, data.edge_index, static_flags, dE_feat, data.batch,
                                         cutoff=self.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
        return ts0, tsK, (mu, log_sigma), h_ref, static_flags

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    aux_w=0.1, e_w=0.10, reactive_atom_weight=3.0,
                    dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0,
                    use_saddle=True, saddle_stationary_w=0.06, saddle_negcurv_w=0.0, saddle_after=30, epoch=1,
                    sigma_reg=6e-3, rank_w=0.25, rank_margin=0.25, rank_pairs=8192):
                        """
                        Model training component
                        """
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, tsK, (mu, log_sigma), h_ref, static_flags = model(data)
        with torch.no_grad():
            tsK_jitter = tsK + 0.03 * torch.randn_like(tsK)
        dE_feat = data.true_dE_norm.unsqueeze(1)
        mu_jit, log_sigma_jit = model.energy_head(
            h_ref, tsK_jitter, data.edge_index, static_flags, dE_feat, data.batch,
            cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP
        )
        mu_for_e, log_sigma_for_e = mu_jit, log_sigma_jit
        loss_saddle = tsK.sum()*0.0
        if use_saddle and (epoch > saddle_after): #saddle point loss
            phase = min(1.0, max(0.0, (epoch - saddle_after) / 50.0))
            s_w = saddle_stationary_w * phase; n_w = saddle_negcurv_w * phase 
            grad_E = torch.autograd.grad(mu.sum(), tsK, create_graph=True, retain_graph=True)[0]
            v = data.delta_rp.clone(); bn = data.batch; G = int(bn.max().item()) + 1
            for g in range(G):
                idx = (bn == g); norm = v[idx].pow(2).sum().sqrt() + 1e-8; v[idx] = v[idx] / norm
            gv = (grad_E * v).sum(); hvp = torch.autograd.grad(gv, tsK, create_graph=True)[0]
            vHv = (hvp * v).sum(dim=-1).mean()
            loss_saddle = s_w*(grad_E**2).sum(dim=-1).mean() + n_w*F.relu(vHv)
        edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
        r, c = data.edge_index
        reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True); reactive_nodes.index_fill_(0, c[edge_change], True)
        w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
        coord_err = (tsK - data.true_ts_coords)**2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
        pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1); true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma_for_e)
        loss_e = 0.5 * ((mu_for_e - y)**2 * inv_var + log_sigma_for_e).mean()
        loss_sigma_reg = sigma_reg * (log_sigma_for_e**2).mean()
        mu_for_rank = mu_for_e.detach() if epoch <= saddle_after else mu_for_e
        loss_rank = pairwise_rank_loss(mu_for_rank, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5)
        loss = geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e + loss_saddle + loss_sigma_reg + rank_w*loss_rank
        optimizer.zero_grad(); loss.backward()
        if grad_clip and grad_clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step(); scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, aux_w=0.1, e_w=0.10, reactive_atom_weight=3.0, dist_w=0.05, geom_ref_w=0.75,
                       sigma_reg=6e-3, rank_w=0.25, rank_margin=0.25, rank_pairs=8192):
                       """
                       Evaluates evalidation loss for one epoch without updating weights
                       """
    model.eval(); total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, tsK, (mu, log_sigma), _, _ = model(data)
            edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
            r, c = data.edge_index
            reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True); reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
            coord_err = (tsK - data.true_ts_coords)**2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
            pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1); true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma)
            loss_e = 0.5 * ((mu - y)**2 * inv_var + log_sigma).mean()
            loss_sigma_reg = sigma_reg * (log_sigma**2).mean()
            loss_rank = pairwise_rank_loss(mu, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5)
            total_loss += float((geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e + loss_sigma_reg + 0.5*rank_w*loss_rank).detach().cpu())
    return total_loss / max(1, len(loader))

def evaluate(model, loader, device):
    """
    Evaluates model performance using RMSD, MAE, and R^2.
    """
    model.eval(); rmsds, maes, preds, trues = [], [], [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            _, tsK, (mu, _), _, _ = model(data)
            rmsds.append(kabsch_align_and_rmsd(tsK, data.true_ts_coords))
            E_p = (mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy()
            for ep, et in zip(E_p, E_t): maes.append(abs(ep - et))
            preds.extend(E_p.tolist()); trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)); mae_avg = float(np.mean(maes))
    ss_res = np.sum((np.array(trues) - np.array(preds))**2); ss_tot = np.sum((np.array(trues) - np.mean(trues))**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    return rmsd_avg, mae_avg, r2

def save_all_xyz(m, loader, device, prefix="1036_xyz/ts_"):
    """
    Saves all predicted TSs as .xyz files.
    """
    m.eval()
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            _, tsK, _, _, _ = m(d)
            atoms = Atoms(numbers=d.atom_types.cpu().numpy(), positions=tsK.cpu().numpy())
            write(f"{prefix}{d.rid}.xyz", atoms)

def finetune_energy_head(model, train_loader, val_loader, device,
                         epochs=30, lr=6e-4, sigma_reg=6e-3,
                         rank_w=0.25, rank_margin=0.25, rank_pairs=8192,
                         mix_start=0.30, mix_end=0.85):
                         """
                         Fine tunes energy head only, generator and refiner frozen during.
                         """
    for n,p in model.named_parameters():
        if not n.startswith('energy_head'): p.requires_grad_(False)
    for p in model.energy_head.parameters(): p.requires_grad_(True)
    opt = Adam(model.energy_head.parameters(), lr=lr, weight_decay=1e-6)
    def step(loader, train=True, epoch_idx=1):
        model.train() if train else model.eval()
        tot = 0.0
        for data in loader:
            data = data.to(device)
            with torch.set_grad_enabled(train):
                h, ts0, static = model.gen(data.atom_types, data.delta_rp, data.initial_ts_coords, data.edge_index, data.edge_attr)
                h_ref, tsK = model.refiner(h, ts0, data.edge_index, static)
                t = (epoch_idx - 1) / max(1, epochs - 1); alpha = float(max(0.0, min(1.0, mix_start + (mix_end - mix_start) * t)))
                ts_mix = (1.0 - alpha) * data.true_ts_coords + alpha * tsK.detach()
                ts_mix_jit = ts_mix + (0.03 if train else 0.0) * torch.randn_like(ts_mix)
                dE_feat = data.true_dE_norm.unsqueeze(1)
                mu, log_sigma = model.energy_head(h_ref.detach(), ts_mix_jit, data.edge_index, static, dE_feat, data.batch,
                                                  cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
                with torch.no_grad():
                    mu_pred_only, _ = model.energy_head(h_ref.detach(), tsK, data.edge_index, static, dE_feat, data.batch,
                                                        cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
                y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma)
                loss = 0.5 * ((mu - y)**2 * inv_var + log_sigma).mean() + sigma_reg*(log_sigma**2).mean() \
                     + rank_w*pairwise_rank_loss(mu, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5) \
                     + 0.1*F.smooth_l1_loss(mu, mu_pred_only)
                if train: opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach().cpu())
        return tot / max(1,len(loader))
    best = float('inf'); best_sd = None
    for ep in range(1, epochs+1):
        tr = step(train_loader, True, epoch_idx=ep); vl = step(val_loader, False, epoch_idx=ep)
        if vl < best and not math.isnan(vl):
            best = vl; best_sd = {k:v.detach().cpu().clone() for k,v in model.energy_head.state_dict().items()}
        if ep==1 or ep%10==0: print(f"[E-FT] Epoch {ep:03d} | Train {tr:.4f} | Val {vl:.4f} | Best {best:.4f}")
    if best_sd is not None: model.energy_head.load_state_dict(best_sd)
    for p in model.parameters(): p.requires_grad_(True)

if __name__ == "__main__":
    """
    Executes model training, validation, and testing
    """
    parser = argparse.ArgumentParser()
    # Arguments that can be modified in submission script
    parser.add_argument('--root', type=str, default='Transition1x_Endpoints')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--gen_layers', type=int, default=6)
    parser.add_argument('--refine_steps', type=int, default=6)
    parser.add_argument('--cutoff', type=float, default=10.0)
    parser.add_argument('--rbf_dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--aux_w_init', type=float, default=0.2)
    parser.add_argument('--outdir', type=str, default='1036')
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--logsig_min', type=float, default=-2.0)
    parser.add_argument('--logsig_max', type=float, default=0.7)
    parser.add_argument('--sigma_reg', type=float, default=0.006)
    parser.add_argument('--rank_w', type=float, default=0.25)
    parser.add_argument('--rank_margin', type=float, default=0.25)
    parser.add_argument('--rank_pairs', type=int, default=8192)
    parser.add_argument('--use_saddle', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--saddle_stationary_w', type=float, default=0.06)
    parser.add_argument('--saddle_negcurv_w', type=float, default=0.005)
    parser.add_argument('--saddle_after', type=int, default=30)
    parser.add_argument('--e_ft', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--e_ft_epochs', type=int, default=30)
    parser.add_argument('--e_ft_lr', type=float, default=6e-4)
    parser.add_argument('--early_stop_patience', type=int, default=40)
    parser.add_argument('--augment_reverse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test_mode', type=str, default='forward',
                    choices=['forward', 'reverse', 'both'])
    args = parser.parse_args()
    #Output directory for .csv, .xyz, and .npz
    os.makedirs(args.outdir, exist_ok=True)
    xyz_outdir = os.path.join(args.outdir, "xyz")
    ckpt_outdir = os.path.join(args.outdir, "checkpoints")
    metrics_outdir = os.path.join(args.outdir, "metrics")
    os.makedirs(xyz_outdir, exist_ok=True)
    os.makedirs(ckpt_outdir, exist_ok=True)
    os.makedirs(metrics_outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #Loads dataset
    dataset = ReactionTSDataset(args.root, edge_cutoff=args.cutoff, edge_rbf_dim=args.rbf_dim,
                                augment_reverse=args.augment_reverse)
    #Builds forward and reverse rxn indexing
    base_keys, is_fwd, fwd_idx_for_base, fwd_Ea = [], [], {}, {} 
    for i, d in enumerate(dataset.data_list):
        base = d.rid[:-4] if d.rid.endswith("_rev") else d.rid
        base_keys.append(base)
        is_fwd.append(d.group == "fwd")
        if d.group == "fwd":
            fwd_idx_for_base[base] = i
            fwd_Ea[base] = d.Ea_raw
    uniq_bases = sorted(fwd_idx_for_base.keys())
    fwd_Ea_array = np.array([fwd_Ea[b] for b in uniq_bases])
    Ea_bins_pairs = pd.qcut(fwd_Ea_array, q=10, labels=False, duplicates='drop')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
    (train_val_pair_idx, test_pair_idx) = next(sss.split(np.zeros(len(uniq_bases)), Ea_bins_pairs))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1/9, random_state=0) 
    (train_pair_rel, val_pair_rel) = next(
        sss2.split(np.zeros(len(train_val_pair_idx)), Ea_bins_pairs[train_val_pair_idx])
    )
    train_pair_idx = train_val_pair_idx[train_pair_rel]
    val_pair_idx   = train_val_pair_idx[val_pair_rel]
    train_bases = set(uniq_bases[i] for i in train_pair_idx)
    val_bases   = set(uniq_bases[i] for i in val_pair_idx)
    test_bases  = set(uniq_bases[i] for i in test_pair_idx)
    train_idx, val_idx, test_idx = [], [], []
    for i, base in enumerate(base_keys):
        if base in train_bases:
            train_idx.append(i)  
        elif base in val_bases:
            val_idx.append(i)    
        elif base in test_bases:
            if args.test_mode == "forward":
                if is_fwd[i]:
                    test_idx.append(i)
            elif args.test_mode == "reverse":
                if not is_fwd[i]:
                    test_idx.append(i)
            elif args.test_mode == "both":
                test_idx.append(i)
    Ea_train = np.array([dataset.data_list[i].Ea_raw for i in train_idx])
    Er_train = np.array([dataset.data_list[i].Er_raw for i in train_idx])
    Ep_train = np.array([dataset.data_list[i].Ep_raw for i in train_idx])
    dE_train = Ep_train - Er_train
    Ea_mean_tr, Ea_std_tr = Ea_train.mean(), Ea_train.std() if Ea_train.std() > 0 else 1e-8
    dE_mean_tr, dE_std_tr = dE_train.mean(), dE_train.std() if dE_train.std() > 0 else 1e-8
    dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_ds  = Subset(dataset, test_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch)
    test_loader  = DataLoader(test_ds,  batch_size=1)
    # Initialize model
    model = GenerateRefineTS(hidden_dim=args.hidden, gen_layers=args.gen_layers,
                             rbf_dim=args.rbf_dim, cutoff=args.cutoff,
                             refine_steps=args.refine_steps, dropout=args.dropout,
                             logsig_min=args.logsig_min, logsig_max=args.logsig_max).to(device)
    for p in model.energy_head.parameters():
        p.requires_grad_(False)
    energy_params = list(model.energy_head.parameters())
    geom_params = [p for n, p in model.named_parameters() if not n.startswith("energy_head")]
    optimizer = Adam([
        {"params": geom_params, "lr": args.lr, "weight_decay": 1e-5},
        {"params": energy_params, "lr": args.lr * 0.1, "weight_decay": 1e-5},
    ])
    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(optimizer, max_lr=3e-4, steps_per_epoch=steps_per_epoch, epochs=args.epochs, pct_start=0.1)
    os.makedirs(args.outdir, exist_ok=True)
    train_losses, val_losses = [], []
    best_val = float('inf'); best_path = os.path.join(args.outdir, 'best_model.pt')
    patience = int(args.early_stop_patience); no_improve = 0
    # Main training loop
    for epoch in range(1, args.epochs + 1):
        if epoch == args.saddle_after + 1:
            for p in model.energy_head.parameters():
                p.requires_grad_(True)
        e_w = 0.02 if epoch <= args.saddle_after else 0.02 + 0.16 * min(1.0, (epoch - args.saddle_after) / 50.0)
        aux_w = args.aux_w_init if epoch <= 30 else 0.0
        for p in geom_params:   p.requires_grad_(True)
        tl = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            aux_w=aux_w, e_w=e_w, reactive_atom_weight=3.0, dist_w=0.05,
            geom_ref_w=0.75, grad_clip=args.grad_clip,
            use_saddle=args.use_saddle, saddle_stationary_w=args.saddle_stationary_w,
            saddle_negcurv_w=args.saddle_negcurv_w, saddle_after=args.saddle_after, epoch=epoch,
            sigma_reg=args.sigma_reg, rank_w=args.rank_w, rank_margin=args.rank_margin, rank_pairs=args.rank_pairs
        )
        vl = validate_one_epoch(model, val_loader, device, aux_w=aux_w, e_w=e_w,
                                reactive_atom_weight=3.0, dist_w=0.05, geom_ref_w=0.75,
                                sigma_reg=args.sigma_reg, rank_w=args.rank_w, rank_margin=args.rank_margin, rank_pairs=args.rank_pairs)
        train_losses.append(float(tl)); val_losses.append(float(vl))
        improved = (vl < best_val) and (not math.isnan(vl))
        if epoch == 1 and not os.path.isfile(best_path):
            torch.save(model.state_dict(), best_path); best_val = vl
        elif improved:
            best_val = vl; torch.save(model.state_dict(), best_path); no_improve = 0
        else:
            no_improve += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train Loss {tl:.4f} | Val Loss {vl:.4f} | Best {best_val:.4f} | e_w {e_w:.3f}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best val {best_val:.4f})")
            break
    if os.path.isfile(best_path):
        try:
            sd = torch.load(best_path, map_location=device, weights_only=True)
            model.load_state_dict(sd)
        except TypeError:
            model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        print("Warning: no best checkpoint saved; using final weights.")
    if args.e_ft:
        print("[E-FT] Starting energy-only fine-tune with ranking...")
        finetune_energy_head(model, train_loader, val_loader, device,
                             epochs=args.e_ft_epochs, lr=args.e_ft_lr,
                             sigma_reg=args.sigma_reg,
                             rank_w=args.rank_w, rank_margin=args.rank_margin, rank_pairs=args.rank_pairs)
        torch.save(model.state_dict(), os.path.join(args.outdir, 'best_model_after_eft.pt'))
        print("[E-FT] Done. Saved best energy-head weights.")
    tr_r, tr_e, tr_r2 = evaluate(model, train_loader, device)
    te_r, te_e, te_r2 = evaluate(model, test_loader, device)
    model.eval()
    te_y, te_p = [], []
    per_rids, per_rmsd, per_abs_err = [], [], []
    geom_times, energy_times, total_times = [], [], []
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            with _cuda_sync():
                t0 = time.perf_counter()
                h, ts0, static = model.gen(data.atom_types, data.delta_rp, data.initial_ts_coords, data.edge_index, data.edge_attr)
                h_ref, tsK = model.refiner(h, ts0, data.edge_index, static)
                t1 = time.perf_counter()
            geom_t = t1 - t0
            rmsd = kabsch_align_and_rmsd(tsK, data.true_ts_coords)
            dE_feat = data.true_dE_norm.unsqueeze(1)
            with _cuda_sync():
                t2 = time.perf_counter()
                mu, _ = model.energy_head(h_ref, tsK, data.edge_index, static, dE_feat, data.batch,
                                          cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
                t3 = time.perf_counter()
            energy_t = t3 - t2; total_t = t3 - t0
            Ea_pred = (mu * data.Ea_std + data.Ea_mean).cpu().numpy()
            Ea_true = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).cpu().numpy()
            rid = data.rid
            te_y.extend(Ea_true.tolist()); te_p.extend(Ea_pred.tolist())
            per_rids.append(rid); per_rmsd.append(rmsd); per_abs_err.append(abs(Ea_true.item() - Ea_pred.item()))
            geom_times.append(geom_t); energy_times.append(energy_t); total_times.append(total_t)
    te_mae = float(np.mean(np.abs(np.array(te_y) - np.array(te_p))))
    te_y_arr = np.array(te_y)
    te_p_arr = np.array(te_p)
    ss_res = np.sum((te_y_arr - te_p_arr) ** 2)
    ss_tot = np.sum((te_y_arr - np.mean(te_y_arr)) ** 2)
    te_r2_final = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    # Per-rxn metric .csv
    per_df = pd.DataFrame({
        'reaction_number': per_rids,
        'rmsd_ang_kabsch': per_rmsd,
        'abs_error_raw_kcal': per_abs_err,
        'Ea_true_kcal': te_y,
        'Ea_pred_kcal': te_p,
        't_geom_s': geom_times,
        't_energy_s': energy_times,
        't_total_s': total_times,
    })
    per_df["direction"] = per_df["reaction_number"].apply(
        lambda x: "reverse" if str(x).endswith("_rev") else "forward"
    )
    direction_summary = (
        per_df.groupby("direction")
        .agg(
            n=("reaction_number", "count"),
            mean_rmsd_ang_kabsch=("rmsd_ang_kabsch", "mean"),
            median_rmsd_ang_kabsch=("rmsd_ang_kabsch", "median"),
            mean_abs_error_kcal=("abs_error_raw_kcal", "mean"),
            median_abs_error_kcal=("abs_error_raw_kcal", "median"),
        )
        .reset_index()
    )
    per_csv_path = os.path.join(args.outdir, 'test_per_reaction_metrics.csv')
    per_df.to_csv(per_csv_path, index=False)
    direction_csv_path = os.path.join(args.outdir, "test_direction_summary.csv")
    direction_summary.to_csv(direction_csv_path, index=False)
    def _summ(a):
        a = np.array(a)
        return dict(median=float(np.median(a)), mean=float(np.mean(a)), p90=float(np.percentile(a,90)), p95=float(np.percentile(a,95)))
    geom_s = _summ(geom_times); ener_s = _summ(energy_times); totl_s = _summ(total_times)
    df_en = pd.read_csv(os.path.join(args.root, 'Transition1x_energies.csv'), dtype={'reaction_number': str})
    Ea_dataset = df_en['activation_energy_kcal'].values
    np.savez(os.path.join(args.outdir, '1036_plots_and_timing_data.npz'),
             train_losses=np.array(train_losses), val_losses=np.array(val_losses),
             train_rmsd_kabsch=float(tr_r), train_mae=float(tr_e),
             test_rmsd_kabsch=float(te_r), test_mae_single=float(te_mae), test_r2_single=float(te_r2_final),
             y_true=np.array(te_y), y_pred=np.array(te_p),
             per_rids=np.array(per_rids), per_rmsd_ang_kabsch=np.array(per_rmsd),
             per_abs_err_raw=np.array(per_abs_err),
             geom_times=np.array(geom_times), energy_times=np.array(energy_times), total_times=np.array(total_times),
             geom_summary=np.array([geom_s['median'], geom_s['mean'], geom_s['p90'], geom_s['p95']]),
             energy_summary=np.array([ener_s['median'], ener_s['mean'], ener_s['p90'], ener_s['p95']]),
             total_summary=np.array([totl_s['median'], totl_s['mean'], totl_s['p90'], totl_s['p95']]),
             Ea_dataset=Ea_dataset,
             Ea_mean_tr=float(Ea_mean_tr), Ea_std_tr=float(Ea_std_tr),
             dE_mean_tr=float(dE_mean_tr), dE_std_tr=float(dE_std_tr))
    save_all_xyz(model, test_loader, device, prefix=os.path.join(xyz_outdir, "ts_"))
    # Prints per split RMSD, MAE, and R^2
    print(f"Train (Kabsch) RMSD: {tr_r:.4f} Å, MAE: {tr_e:.4f} kcal/mol, R²: {tr_r2:.4f}")
    print(f"Test  (Kabsch) RMSD: {te_r:.4f} Å, MAE: {te_mae:.4f} kcal/mol, R²: {te_r2_final:.4f}")
    print("\nDirection-specific test metrics:")
    print(direction_summary.to_string(index=False))
    print(f"Saved direction summary to: {direction_csv_path}")
    print(f"[Timing per reaction] geometry median {geom_s['median']*1000:.1f} ms | energy median {ener_s['median']*1000:.1f} ms | total median {totl_s['median']*1000:.1f} ms")
    print(f"Saved per-reaction metrics to: {per_csv_path}")
    print("Total runtime: %.2f s" % (time.time() - t_py_start))
