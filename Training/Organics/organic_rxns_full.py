"""
GRETS organic transition state and activation barrier prediction.
"""

import time, os, math, argparse, contextlib, random, json, shutil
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
    Safeguard only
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
    """Load endpoint/TS structures and convert each reaction to a PyG graph.
    Expected geometry names are r<ID>.xyz, p<ID>.xyz and ts<ID>.xyz. 
    Edge features: RBF encodings of midpoint, reactant, and product plus bond break/form flags.
    """
    def __init__(self, root, csv_name="Transition1x_energies.csv", geom_dir="geometries",
                 bond_thresh=1.6, edge_cutoff=8.0, edge_rbf_dim=16,
                 augment_reverse=False):
        self.root, self.geom_dir = root, geom_dir
        self.edge_cutoff, self.edge_rbf_dim = float(edge_cutoff), int(edge_rbf_dim)
        df = pd.read_csv(os.path.join(root, csv_name), dtype={"reaction_number": str})
        df = df[df["activation_energy_kcal"] < 180.0].copy() #only keeps reactions with Ea < 180kcal/mol
        Ea_vals = df["activation_energy_kcal"].values
        self.Ea_mean, self.Ea_std = Ea_vals.mean(), Ea_vals.std() if Ea_vals.std() > 0 else 1e-8
        self.data_list, self.raw_Ea = [], []
        def make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=True):
            """Create one forward or reverse from reaction triplet"""
            if forward:
                posR = cr
                posP = cp
                Ea_use = Ea
                group = "fwd"
                rid_use = f"{rid}"
            else:
                posR = cp
                posP = cr
                # Endpoint energies are used only to construct the reverse training label.
                # They are not model inputs or required for inference.
                Ea_use = Ea - (Ep - Er)
                group = "rev"
                rid_use = f"{rid}_rev"
            c0 = 0.5 * (posR + posP) # midpoint coordinates
            dist_0 = torch.cdist(c0, c0)
            dist_r = torch.cdist(posR, posR)
            dist_p = torch.cdist(posP, posP)
            union_mask = (
                ((dist_0 > 0) & (dist_0 <= self.edge_cutoff)) |
                ((dist_r > 0) & (dist_r <= self.edge_cutoff)) |
                ((dist_p > 0) & (dist_p <= self.edge_cutoff))
            )
            i, j = union_mask.nonzero(as_tuple=True)
            ei = torch.stack([i, j], dim=0)
            centers = torch.linspace(0, self.edge_cutoff, self.edge_rbf_dim)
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
            d = Data(
                atom_types=z,
                initial_ts_coords=c0,
                edge_index=ei,
                edge_attr=edge_attr,
                true_ts_coords=cts,
                true_Ea_norm=torch.tensor((Ea_use - self.Ea_mean) / self.Ea_std, dtype=torch.float),
            )
            d.posR, d.posP = posR, posP
            d.edge_change = ((rc_break + rc_form).squeeze(1) > 0)
            d.num_nodes = z.size(0)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.rid = rid_use
            d.group = group
            d.Ea_raw = float(Ea_use)
            return d, Ea_use
        for row in df.itertuples(index=False):
            rid = row.reaction_number
            Ea = float(row.activation_energy_kcal)
            Er = float(row.reactant_energy_kcal) if augment_reverse else None
            Ep = float(row.product_energy_kcal) if augment_reverse else None
            try:
                r_atoms = read(os.path.join(self.root, self.geom_dir, f"r{rid}.xyz"))
                p_atoms = read(os.path.join(self.root, self.geom_dir, f"p{rid}.xyz"))
                ts_atoms = read(os.path.join(self.root, self.geom_dir, f"ts{rid}.xyz"))
            except FileNotFoundError:
                #skips incomplete triples, will not terminate if one reaction is incomplete
                continue
            cr = torch.tensor(r_atoms.get_positions(), dtype=torch.float)
            cp = torch.tensor(p_atoms.get_positions(), dtype=torch.float)
            cts = torch.tensor(ts_atoms.get_positions(), dtype=torch.float)
            z = torch.tensor(r_atoms.get_atomic_numbers(), dtype=torch.long)
            d_fwd, Ea_fwd = make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=True)
            self.data_list.append(d_fwd)
            self.raw_Ea.append(Ea_fwd)
            if augment_reverse:
                d_rev, Ea_rev = make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=False)
                self.data_list.append(d_rev)
                self.raw_Ea.append(Ea_rev)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    def set_stats(self, Ea_mean, Ea_std):
        """Apply training set normalization statistics to each graph"""
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d.Ea_raw - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std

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
        #Each atom receives displacement magnitude from both R/P
        endpoint_scalars = torch.cat([
            torch.linalg.norm(x0 - posR, dim=1, keepdim=True),
            torch.linalg.norm(x0 - posP, dim=1, keepdim=True),
        ], dim=1)
        h = self.atom_emb(atom_types) + self.endpoint_node(endpoint_scalars)
        x = x0
        edge_context = self.edge_encoder(x, posR, posP, edge_index, static_flags)
        #Alternate global graph attention with coord updates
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
        #Random edge removal regularizes during training
        if self.training and self.edge_drop > 0.0 and e.size(0) > 0:
            keep = torch.rand(e.size(0), device=e.device) > self.edge_drop
            r, c, e, static_flags = r[keep], c[keep], e[keep], static_flags[keep]
        #Edge flags define a graph level reactivity fraction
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

def energy_objective(mu, logvar, y, energy_loss="gaussian", mae_weight=0.0, student_df=4.0):
    # All residuals are in normalized activation-barrier units.
    # For probabilistic losses the existing head represents log variance.
    residual = mu - y
    if energy_loss == "gaussian":
        loss = 0.5 * (residual.square() * torch.exp(-logvar) + logvar).mean()
    elif energy_loss == "laplace":
        # Var = 2*b**2; convert log variance to log Laplace scale.
        log_b = 0.5 * (logvar - math.log(2.0))
        loss = (residual.abs() * torch.exp(-log_b) + log_b).mean()
    elif energy_loss == "student":
        # Var = nu*s**2/(nu-2), nu > 2.
        log_s2 = logvar + math.log((student_df - 2.0) / student_df)
        loss = (0.5 * log_s2 + 0.5 * (student_df + 1.0) * torch.log1p(
            residual.square() * torch.exp(-log_s2) / student_df)).mean()
    elif energy_loss == "smooth_l1":
        loss = F.smooth_l1_loss(mu, y, beta=0.1)
    else:
        raise ValueError(energy_loss)
    return loss + mae_weight * F.l1_loss(mu, y)

def uncertainty_penalty(logvar, sigma_reg, energy_loss):
    if energy_loss == "smooth_l1":
        return logvar.new_zeros(())
    return sigma_reg * logvar.square().mean()

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    e_w=0.10, reactive_atom_weight=3.0,
                    dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0,
                    sigma_reg=6e-3, mae_weight=0.0, energy_loss="gaussian", student_df=4.0):
    """Train full model for one epoch"""
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, (mu, log_sigma), h, static_flags = model(data)
        with torch.no_grad():
            ts0_jitter = ts0 + 0.03 * torch.randn_like(ts0)
        mu_jit, log_sigma_jit = model.energy_head(
            h, ts0_jitter, data.edge_index, static_flags, data.batch,
            cutoff=model.gen.cutoff, posR=data.posR, posP=data.posP
        )
        mu_for_e, log_sigma_for_e = mu_jit, log_sigma_jit
        edge_change = data.edge_attr[:, -2:].sum(1) > 0
        r, c = data.edge_index
        reactive_nodes = torch.zeros(
            ts0.size(0), device=ts0.device, dtype=torch.bool
        )
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True)
            reactive_nodes.index_fill_(0, c[edge_change], True)
        #Emphasize atoms participating in bond changes
        w = torch.ones(ts0.size(0), device=ts0.device)
        w[reactive_nodes] = reactive_atom_weight
        coord_err = (ts0 - data.true_ts_coords) ** 2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        pred_d = torch.linalg.norm(ts0[r] - ts0[c], dim=1)
        true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        y = data.true_Ea_norm
        loss_e = energy_objective(mu_for_e, log_sigma_for_e, y, energy_loss, mae_weight, student_df)
        loss_sigma_reg = uncertainty_penalty(log_sigma_for_e, sigma_reg, energy_loss)
        loss = (geom_ref_w * loss_geom_ref + dist_w * loss_dist + e_w * loss_e + loss_sigma_reg)
        optimizer.zero_grad()
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, e_w=0.10, reactive_atom_weight=3.0,
                       dist_w=0.05, geom_ref_w=0.75, sigma_reg=6e-3, mae_weight=0.0, energy_loss="gaussian", student_df=4.0):
    """Evaluate objective without gradient updates"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, (mu, log_sigma), _, _ = model(data)
            edge_change = data.edge_attr[:, -2:].sum(1) > 0
            r, c = data.edge_index
            reactive_nodes = torch.zeros(ts0.size(0), device=ts0.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True)
                reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(ts0.size(0), device=ts0.device)
            w[reactive_nodes] = reactive_atom_weight
            coord_err = (ts0 - data.true_ts_coords) ** 2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            pred_d = torch.linalg.norm(ts0[r] - ts0[c], dim=1)
            true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            y = data.true_Ea_norm
            loss_e = energy_objective(mu, log_sigma, y, energy_loss, mae_weight, student_df)
            loss_sigma_reg = uncertainty_penalty(log_sigma, sigma_reg, energy_loss)
            total_loss += float(
                (geom_ref_w * loss_geom_ref
                    + dist_w * loss_dist
                    + e_w * loss_e
                    + loss_sigma_reg
                ).detach().cpu())
    return total_loss / max(1, len(loader))

def evaluate(model, loader, device):
    """Return RMSD, MAE, and R^2"""
    model.eval()
    rmsds, maes, preds, trues = [], [], [], [] #empty list for eval.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, (mu, _), _, _ = model(data)
            for g in range(data.num_graphs):
                mask = data.batch == g
                rmsds.append(kabsch_align_and_rmsd(ts0[mask], data.true_ts_coords[mask]))
            E_p = (mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy()
            for ep, et in zip(E_p, E_t):
                maes.append(abs(ep - et)) #calc and append mae
            preds.extend(E_p.tolist()) #save pred energyies
            trues.extend(E_t.tolist()) #save true energies
    rmsd_avg = float(np.mean(rmsds)) #average rmsd
    mae_avg = float(np.mean(maes)) #average mae
    ss_res = np.sum((np.array(trues) - np.array(preds)) ** 2) 
    ss_tot = np.sum((np.array(trues) - np.mean(trues)) ** 2)
    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0
        else float('nan')
    )
    return rmsd_avg, mae_avg, r2

def save_all_xyz(m, loader, device, prefix="pred_xyz/ts_"):
    """Write predictes TS coords as .xyz file and save all with ts_<ID>.xyz"""
    m.eval()
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            ts0, _, _, _ = m(d)
            atoms = Atoms(
                numbers=d.atom_types.cpu().numpy(),
                positions=ts0.cpu().numpy()
            )
            write(f"{prefix}{d.rid}.xyz", atoms)

def finetune_energy_head(model, train_loader, val_loader, device,
                         epochs=30, lr=6e-4, sigma_reg=6e-3,
                         mix_start=0.30, mix_end=0.85, mae_weight=0.0, predicted_selection=False, selection_loader=None, energy_loss="gaussian", student_df=4.0):
    """Fine tune energy head on progressively more pred TS geom.
    Early epochs us TS coords closer to Ref. TS coords, later epochs generates TS coords"""
    for n, p in model.named_parameters():
        if not n.startswith('energy_head'):
            p.requires_grad_(False)
    for p in model.energy_head.parameters():
        p.requires_grad_(True)
    opt = Adam(
        model.energy_head.parameters(),
        lr=lr,
        weight_decay=1e-6
    )
    def step(loader, train=True, epoch_idx=1):
        model.train() if train else model.eval()
        if predicted_selection:
            model.gen.eval()
        tot = 0.0
        for data in loader:
            data = data.to(device)
            with torch.set_grad_enabled(train):
                h, ts0, static = model.gen(
                    data.atom_types,
                    data.initial_ts_coords,
                    data.posR,
                    data.posP,
                    data.edge_index,
                    data.edge_attr
                )
                t = (epoch_idx - 1) / max(1, epochs - 1)
                alpha = float(max(0.0, min(1.0, mix_start + (mix_end - mix_start) * t)))
                ts_mix = ((1.0 - alpha) * data.true_ts_coords + alpha * ts0.detach())
                ts_mix_jit = (ts_mix + (0.03 if train else 0.0) * torch.randn_like(ts_mix))
                mu, log_sigma = model.energy_head(
                    h.detach(),
                    ts_mix_jit,
                    data.edge_index,
                    static,
                    data.batch,
                    cutoff=model.gen.cutoff, posR=data.posR, posP=data.posP
                )
                with torch.no_grad():
                    mu_pred_only, _ = model.energy_head(
                        h.detach(),
                        ts0,
                        data.edge_index,
                        static,
                        data.batch,
                        cutoff=model.gen.cutoff, posR=data.posR, posP=data.posP
                    )
                y = data.true_Ea_norm
                loss = (energy_objective(mu, log_sigma, y, energy_loss, mae_weight, student_df)
                        + uncertainty_penalty(log_sigma, sigma_reg, energy_loss)
                        + 0.1 * F.smooth_l1_loss(mu, mu_pred_only))
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            tot += float(loss.detach().cpu())
        return tot / max(1, len(loader))
    best = float('inf')
    best_sd = None
    if predicted_selection:
        best = evaluate(model, selection_loader, device)[1]
        best_sd = {k: v.detach().cpu().clone() for k,v in model.energy_head.state_dict().items()}
    history = []
    for ep in range(1, epochs + 1):
        tr = step(train_loader, True, epoch_idx=ep)
        vl = evaluate(model, selection_loader, device)[1] if predicted_selection else step(val_loader, False, epoch_idx=ep)
        history.append(dict(epoch=ep, train_loss=tr, val_loss=vl))
        if vl < best and not math.isnan(vl):
            best = vl
            best_sd = {
                k: v.detach().cpu().clone()
                for k, v in model.energy_head.state_dict().items()
            }
        if ep == 1 or ep % 10 == 0:
            print(
                f"[E-FT] Epoch {ep:03d} | "
                f"Train {tr:.4f} | Val {vl:.4f} | "
                f"Best {best:.4f}"
            )
    if best_sd is not None:
        model.energy_head.load_state_dict(best_sd)
    for p in model.parameters():
        p.requires_grad_(True)
    return history

def evaluate_with_details(model, loader, device, xyz_dir=None, timed=False):
    """Save one row per reaction, aligned RMSD, barrier, uncertainty and optional XYZ."""
    model.eval()
    rows = []
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    with torch.no_grad():
        if timed:
            # Warm up the GPU before recording synchronized model forward timings.
            for data in loader:
                model(data.to(device))
                break
        for data in loader:
            data = data.to(device)
            if timed:
                if data.num_graphs != 1:
                    raise ValueError('Timing and XYZ export require batch size one.')
                sync(); start = time.perf_counter()
                h, ts0, static = model.gen(data.atom_types, data.initial_ts_coords,
                    data.posR, data.posP, data.edge_index, data.edge_attr)
                sync(); middle = time.perf_counter()
                mu, logvar = model.energy_head(h, ts0, data.edge_index, static, data.batch,
                    cutoff=model.gen.cutoff, posR=data.posR, posP=data.posP)
                sync(); end = time.perf_counter()
            else:
                ts0, (mu, logvar), _, _ = model(data)
            pred = (mu * data.Ea_std + data.Ea_mean).cpu().numpy().ravel()
            true = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).cpu().numpy().ravel()
            # The organic head predicts log variance, not log Laplace scale.
            std = (torch.exp(0.5 * logvar) * data.Ea_std).cpu().numpy().ravel()
            for g in range(data.num_graphs):
                mask = data.batch == g
                rid = str(data.rid[g])
                rmsd = kabsch_align_and_rmsd(ts0[mask], data.true_ts_coords[mask])
                initial = kabsch_align_and_rmsd(data.initial_ts_coords[mask], data.true_ts_coords[mask])
                err = float(pred[g] - true[g])
                row = dict(rid=rid, n_atoms=int(mask.sum().item()), rmsd_A_kabsch=rmsd,
                           E_pred_kcalmol=float(pred[g]), E_true_kcalmol=float(true[g]),
                           mae_kcalmol=abs(err), initial_rmsd_A_kabsch=initial,
                           signed_error_kcalmol=err, laplace_b_kcalmol=float(std[g]/math.sqrt(2)),
                           pred_std_kcalmol=float(std[g]), split_index=len(rows),
                           direction='reverse' if rid.endswith('_rev') else 'forward',
                           reaction_number=rid, rmsd_ang_kabsch=rmsd, abs_error_raw_kcal=abs(err),
                           Ea_true_kcal=float(true[g]), Ea_pred_kcal=float(pred[g]))
                if timed:
                    row.update(t_geom_s=middle-start, t_energy_s=end-middle,
                               t_total_s=end-start, inference_ms=(end-start)*1000)
                if xyz_dir is not None:
                    filename = f'ts_internal_{rid}.xyz'
                    atoms = Atoms(numbers=data.atom_types[mask].cpu().numpy(), positions=ts0[mask].cpu().numpy())
                    write(os.path.join(xyz_dir, filename), atoms)
                    row['xyz_file'] = os.path.join('xyz', filename)
                rows.append(row)
    return pd.DataFrame(rows)

def summarize_metrics(df):
    """Average per-reaction errors and compute R² from all barriers in a split."""
    y = df.E_true_kcalmol.to_numpy()
    pred = df.E_pred_kcalmol.to_numpy()
    ss_tot = np.sum((y-y.mean())**2)
    result = dict(rmsd=float(df.rmsd_A_kabsch.mean()), mae=float(df.mae_kcalmol.mean()),
                  r2=float(1-np.sum((y-pred)**2)/ss_tot) if ss_tot > 0 else None, n=len(df))
    if 'inference_ms' in df:
        result.update(avg_ms=float(df.inference_ms.mean()), total_s=float(df.t_total_s.sum()))
    return result


if __name__ == "__main__":
    """Executes model training, validation, testing, evaluation, and prints outputs"""
    parser = argparse.ArgumentParser()
    #Arguments that can be modified in submission script
    parser.add_argument('--root', type=str, default='/data/hherndon/Transition1x_Endpoints')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--gen_layers', type=int, default=12)
    parser.add_argument('--cutoff', type=float, default=10.0)
    parser.add_argument('--rbf_dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--outdir', type=str, default='results/seed_42_manual') #main output directory
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--logsig_min', type=float, default=-2.0)
    parser.add_argument('--logsig_max', type=float, default=0.7)
    parser.add_argument('--sigma_reg', type=float, default=0.006)
    parser.add_argument('--energy_warmup', type=int, default=30)
    parser.add_argument('--energy_ramp', type=int, default=50)
    parser.add_argument('--e_ft', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--e_ft_epochs', type=int, default=30)
    parser.add_argument('--e_ft_lr', type=float, default=6e-4)
    parser.add_argument('--early_stop_patience', type=int, default=40)
    parser.add_argument('--augment_reverse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test_mode', type=str, default='forward',
                        choices=['forward', 'reverse', 'both'])
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to an existing model checkpoint to load')
    parser.add_argument('--eval_only', action=argparse.BooleanOptionalAction, default=False,
                        help='Skip training and only evaluate the supplied checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--endpoints', action='store_true')
    parser.add_argument('--reactive_pool', action='store_true')
    parser.add_argument('--mae_weight', type=float, default=0.0)
    parser.add_argument('--energy_dropout', type=float, default=0.3)
    parser.add_argument('--msg_drop', type=float, default=0.10)
    parser.add_argument('--energy_wd', type=float, default=1e-5)
    parser.add_argument('--improved_ft', action='store_true')
    parser.add_argument('--select_mae', action='store_true')
    parser.add_argument('--validation_only', action='store_true', help='Optional validation-only run; full testing is the default')
    parser.add_argument('--history', type=str, default=None, help='Existing training_history.csv for checkpoint-only evaluation')
    parser.add_argument('--check_reference_split', action='store_true', help='Check the expected Transition1x split sizes')
    parser.add_argument('--energy_loss', choices=['gaussian','laplace','student','smooth_l1'], default='laplace')
    parser.add_argument('--student_df', type=float, default=4.0)
    parser.add_argument('--max_energy_weight', type=float, default=0.35)
    parser.add_argument('--geom_weight', type=float, default=1.25)
    parser.add_argument('--dist_weight', type=float, default=0.05)
    parser.add_argument('--reactive_atom_weight', type=float, default=3.0)
    parser.add_argument('--energy_layers', type=int, default=6)
    args = parser.parse_args()
    if args.energy_warmup < 0 or args.energy_ramp < 1 or args.epochs < args.energy_warmup + args.energy_ramp:
        parser.error("Require nonnegative warmup, positive ramp, and epochs >= warmup + ramp")
    if args.geom_weight <= 0 or args.dist_weight < 0 or args.reactive_atom_weight <= 0 or args.energy_layers < 1:
        parser.error('Invalid geometry, distance, reactive atom weight or energy layer count')
    if args.student_df <= 2 or args.max_energy_weight < 0.02:
        parser.error('student_df must exceed 2 and max_energy_weight must be >= 0.02')
    if args.energy_loss != "laplace":
        parser.error("The final organic model uses Laplace NLL.")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    if args.eval_only and args.checkpoint is None:
        parser.error('--eval_only requires --checkpoint PATH')
    #Output directories, subfolders in main output folder
    # Keep each final run separate; never overwrite an existing checkpoint.
    if os.path.exists(os.path.join(args.outdir, "best_model_after_eft.pt")) or os.path.exists(os.path.join(args.outdir, "best_model.pt")):
        raise FileExistsError(f"Choose a new output directory: {args.outdir}")
    os.makedirs(args.outdir, exist_ok=True)
    xyz_outdir = os.path.join(args.outdir, "xyz")
    os.makedirs(xyz_outdir, exist_ok=True)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    #load dataset and make graphs
    dataset = ReactionTSDataset(
        args.root,
        edge_cutoff=args.cutoff,
        edge_rbf_dim=args.rbf_dim,
        augment_reverse=args.augment_reverse
    )
    #Track parent reaction of each directional example
    #Keeps fwd and rev graphs of same reaction in the same split
    #Data leakage = bad
    base_keys, is_fwd, fwd_idx_for_base, fwd_Ea = [], [], {}, {}
    for i, d in enumerate(dataset.data_list):
        base = (
            d.rid[:-4]
            if d.rid.endswith("_rev")
            else d.rid
        )
        base_keys.append(base)
        is_fwd.append(d.group == "fwd")
        if d.group == "fwd":
            fwd_idx_for_base[base] = i
            fwd_Ea[base] = d.Ea_raw
    uniq_bases = sorted(fwd_idx_for_base.keys())
    fwd_Ea_array = np.array([
        fwd_Ea[b]
        for b in uniq_bases])
    #Stratify fwd barriers so all splits cover comparable energy ranges
    Ea_bins_pairs = pd.qcut(fwd_Ea_array, q=10, labels=False, duplicates='drop')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
    train_val_pair_idx, test_pair_idx = next(sss.split(np.zeros(len(uniq_bases)), Ea_bins_pairs))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1 / 9, random_state=0)
    train_pair_rel, val_pair_rel = next(
        sss2.split(
            np.zeros(len(train_val_pair_idx)),
            Ea_bins_pairs[train_val_pair_idx]))
    train_pair_idx = train_val_pair_idx[train_pair_rel]
    val_pair_idx = train_val_pair_idx[val_pair_rel]
    train_bases = set(
        uniq_bases[i]
        for i in train_pair_idx
    )
    val_bases = set(
        uniq_bases[i]
        for i in val_pair_idx
    )
    test_bases = set(
        uniq_bases[i]
        for i in test_pair_idx
    )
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
    #Normalization stats from training ONLY, leakage = bad
    Ea_train = np.array([
        dataset.data_list[i].Ea_raw
        for i in train_idx
    ])
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr = (
        Ea_train.std()
        if Ea_train.std() > 0
        else 1e-8
    )
    dataset.set_stats(Ea_mean_tr, Ea_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    test_ds = Subset(dataset, test_idx)
    #Test batches contain one rxn because rmsd and .xyz are per graph
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)
    test_loader = DataLoader(test_ds, batch_size=1)
    selection_loader = DataLoader(Subset(dataset, [i for i in val_idx if is_fwd[i]]), batch_size=args.batch)
    # Record parent reaction IDs and direction for reproducibility.
    pd.DataFrame([(dataset.data_list[i].rid, int(i), split, dataset.data_list[i].group)
                  for split, ids in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]
                  for i in ids], columns=["rid", "row_index", "split", "direction"]).to_csv(
                      os.path.join(args.outdir, "split_manifest.csv"), index=False)
    print(f"Split: train={len(train_ds)}, validation={len(val_ds)}, test={len(test_ds)}; unique reactions={len(uniq_bases)}")
    if args.check_reference_split and (len(test_ds) != 1007):
        raise ValueError("Unexpected dataset or test count; compare with the selected schedule run.")
    config = vars(args).copy()
    config.update(midpoint='unbiased', alpha=0.5, attention_heads=4, max_lr=3e-4,
                  split_seed=0, energy_rbf_dim=32, weight_decay=1e-5,
                  uncertainty_output='log variance in normalized barrier units',
                  rmsd_definition='Kabsch aligned Cartesian component RMSE (3N); mean over reactions',
                  Ea_mean=float(Ea_mean_tr), Ea_std=float(Ea_std_tr),
                  n_train=len(train_ds), n_val=len(val_ds), n_test_internal=len(test_ds),
                  torch_version=str(torch.__version__), device=str(device))
    with open(os.path.join(args.outdir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    #Model construction
    model = GenerateTS(
        hidden_dim=args.hidden,
        gen_layers=args.gen_layers,
        rbf_dim=args.rbf_dim,
        cutoff=args.cutoff,
        dropout=args.dropout,
        logsig_min=args.logsig_min,
        logsig_max=args.logsig_max, endpoints=args.endpoints, reactive_pool=args.reactive_pool,
        energy_dropout=args.energy_dropout, msg_drop=args.msg_drop, energy_layers=args.energy_layers
    ).to(device)
    train_losses, val_losses = [], []
    energy_weights, ft_history = [], []
    best_epoch = None
    best_val = None
    pre_e = None
    #Checkpoint evaluation
    if args.eval_only:
        print(f"Loading checkpoint: {args.checkpoint}")
        try:
            sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
        except TypeError:
            sd = torch.load(args.checkpoint, map_location=device)
        # Support both plain state_dict checkpoints and wrapped checkpoints.
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        elif isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd)
        print("Checkpoint loaded successfully. Skipping training.")
        # No learning curves are invented for a checkpoint-only run.
        if args.history:
            history = pd.read_csv(args.history)
            train_losses = history['train_loss'].tolist()
            val_losses = history['val_loss'].tolist()
            energy_weights = history['energy_weight'].tolist()
            shutil.copyfile(args.history, os.path.join(args.outdir, 'training_history.csv'))
    else:
    #Model training
        for p in model.energy_head.parameters():
            p.requires_grad_(False)
        energy_params = list(model.energy_head.parameters())
        geom_params = [
            p for n, p in model.named_parameters()
            if not n.startswith("energy_head")]
        optimizer = Adam([
            {
                "params": geom_params,
                "lr": args.lr,
                "weight_decay": 1e-5
            },
            {
                "params": energy_params,
                "lr": args.lr * 0.1,
                "weight_decay": args.energy_wd
            },])
        steps_per_epoch = max(1, len(train_loader))
        scheduler = OneCycleLR(
            optimizer,
            max_lr=3e-4,
            steps_per_epoch=steps_per_epoch,
            epochs=args.epochs,
            pct_start=0.1
        )
        best_val = float('inf')
        best_path = os.path.join(args.outdir, 'best_model.pt')
        patience = int(args.early_stop_patience)
        no_improve = 0
        for epoch in range(
            1,
            args.epochs + 1
        ):
            if epoch == args.energy_warmup + 1:
                for p in model.energy_head.parameters():
                    p.requires_grad_(True)
            e_w = (
                0.02
                if epoch <= args.energy_warmup
                else 0.02 + (args.max_energy_weight - 0.02) * min(1.0, (epoch - args.energy_warmup) / float(args.energy_ramp)))
            for p in geom_params:
                p.requires_grad_(True)
            tl = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                e_w=e_w,
                reactive_atom_weight=args.reactive_atom_weight,
                dist_w=args.dist_weight,
                geom_ref_w=args.geom_weight,
                grad_clip=args.grad_clip,
                sigma_reg=args.sigma_reg, mae_weight=args.mae_weight,
                energy_loss=args.energy_loss, student_df=args.student_df
            )
            vl = validate_one_epoch(
                model,
                val_loader,
                device,
                e_w=e_w,
                reactive_atom_weight=args.reactive_atom_weight,
                dist_w=args.dist_weight,
                geom_ref_w=args.geom_weight,
                sigma_reg=args.sigma_reg, mae_weight=args.mae_weight,
                energy_loss=args.energy_loss, student_df=args.student_df
            )
            train_losses.append(float(tl))
            val_losses.append(float(vl))
            energy_weights.append(float(e_w))
            eligible = epoch >= args.energy_warmup + args.energy_ramp
            if eligible:
                score = evaluate(model, selection_loader, device)[1] if args.select_mae else vl
                if math.isfinite(score) and score < best_val:
                    best_val = score
                    best_epoch = epoch
                    torch.save(model.state_dict(), best_path)
                    no_improve = 0
                else:
                    no_improve += 1
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train Loss {tl:.4f} | "
                    f"Val Loss {vl:.4f} | "
                    f"Best {best_val:.4f} | "
                    f"e_w {e_w:.3f}"
                )
            if eligible and no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best val {best_val:.4f})")
                break
        # Save learning curves before fine-tuning and testing.
        pd.DataFrame({'epoch': np.arange(1, len(train_losses)+1), 'train_loss': train_losses,
                      'val_loss': val_losses, 'energy_weight': energy_weights}).to_csv(
                          os.path.join(args.outdir, 'training_history.csv'), index=False)
        if os.path.isfile(best_path):
            try:
                sd = torch.load(
                    best_path,
                    map_location=device,
                    weights_only=True)
                model.load_state_dict(sd)
            except TypeError:
                model.load_state_dict(
                    torch.load(
                        best_path,
                        map_location=device))
        else:
            raise RuntimeError("No finite validation checkpoint after the energy ramp.")
        pre_r, pre_e, pre_r2 = evaluate(model, selection_loader, device)
        print(f"Pre-FT forward validation MAE: {pre_e:.4f}")
        if args.e_ft:
            print("[E-FT] Starting energy-only fine-tune...")
            ft_history = finetune_energy_head(
                model,
                train_loader,
                val_loader,
                device,
                epochs=40 if args.improved_ft else args.e_ft_epochs,
                lr=1e-4 if args.improved_ft else args.e_ft_lr,
                mix_start=0.70 if args.improved_ft else 0.30,
                mix_end=1.0 if args.improved_ft else 0.85,
                predicted_selection=args.improved_ft, selection_loader=selection_loader,
                sigma_reg=args.sigma_reg, mae_weight=args.mae_weight,
                energy_loss=args.energy_loss, student_df=args.student_df
            )
            torch.save(
                model.state_dict(),
                os.path.join(
                    args.outdir,
                    'best_model_after_eft.pt'))
            print("[E-FT] Done. Saved best energy-head weights.")
            pd.DataFrame(ft_history).to_csv(os.path.join(args.outdir, 'energy_finetune_history.csv'), index=False)
    # Save the exact final weights under the repository filename.
    if args.eval_only:
        torch.save(model.state_dict(), os.path.join(args.outdir, 'best_model_after_eft.pt' if args.e_ft else 'best_model.pt'))
    final_path = os.path.join(args.outdir, 'best_model_after_eft.pt' if args.e_ft else 'best_model.pt')
    shutil.copyfile(final_path, os.path.join(args.outdir, 'organics_best_model_after_eft.pt'))
    config.update(best_epoch=best_epoch, best_val_loss=best_val, final_checkpoint=os.path.basename(final_path))
    with open(os.path.join(args.outdir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    vr, ve, vr2 = evaluate(model, selection_loader, device)
    result = dict(val_mae=ve, val_rmsd=vr, val_r2=vr2, seed=args.seed,
                  pre_ft_val_mae=pre_e, n_val_forward=len(selection_loader.dataset), config=vars(args))
    with open(os.path.join(args.outdir, 'validation.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(result)
    if args.validation_only:
        raise SystemExit(0)
    # Evaluate each split after loading the final validation-selected checkpoint.
    # Training/validation use the existing batch size, but RMSD is computed per graph.
    train_df = evaluate_with_details(model, DataLoader(train_ds, batch_size=args.batch), device)
    val_df = evaluate_with_details(model, val_loader, device)
    test_df = evaluate_with_details(model, test_loader, device, xyz_dir=xyz_outdir, timed=True)
    train_df.to_csv(os.path.join(args.outdir, 'train_per_reaction_metrics.csv'), index=False)
    val_df.to_csv(os.path.join(args.outdir, 'validation_per_reaction_metrics.csv'), index=False)
    test_df.to_csv(os.path.join(args.outdir, 'internal_test_per_reaction_metrics.csv'), index=False)
    test_df.to_csv(os.path.join(args.outdir, 'test_per_reaction_metrics.csv'), index=False)
    direction_summary = test_df.groupby('direction').agg(
        n=('rid', 'count'), mean_rmsd_ang_kabsch=('rmsd_A_kabsch', 'mean'),
        median_rmsd_ang_kabsch=('rmsd_A_kabsch', 'median'),
        mean_abs_error_kcal=('mae_kcalmol', 'mean'),
        median_abs_error_kcal=('mae_kcalmol', 'median')).reset_index()
    direction_summary.to_csv(os.path.join(args.outdir, 'test_direction_summary.csv'), index=False)
    final_metrics = {name: summarize_metrics(df) for name, df in
                     [('train', train_df), ('validation', val_df), ('internal', test_df)]}
    final_metrics['validation_forward'] = summarize_metrics(val_df[val_df.direction == 'forward'])
    with open(os.path.join(args.outdir, 'test_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=2)
    tr, va, te = [final_metrics[key] for key in ('train', 'validation', 'internal')]
    plot_arrays = {}
    for name, df in [('train', train_df), ('val', val_df), ('test_int', test_df)]:
        for column in ('rid', 'n_atoms', 'rmsd_A_kabsch', 'E_pred_kcalmol', 'E_true_kcalmol',
                       'mae_kcalmol', 'initial_rmsd_A_kabsch', 'signed_error_kcalmol',
                       'laplace_b_kcalmol', 'pred_std_kcalmol', 'direction'):
            plot_arrays[f'{name}_{column}'] = df[column].to_numpy(dtype=str if column in ('rid', 'direction') else None)
    plot_arrays['test_int_times_s'] = test_df.t_total_s.to_numpy()
    geom_times = test_df.t_geom_s.to_numpy()
    energy_times = test_df.t_energy_s.to_numpy()
    total_times = test_df.t_total_s.to_numpy()
    def timing_summary(values):
        return np.array([np.median(values), np.mean(values), np.percentile(values, 90), np.percentile(values, 95)])
    np.savez(os.path.join(args.outdir, 'plots_and_timing_data.npz'),
             train_losses=np.array(train_losses), val_losses=np.array(val_losses),
             energy_weights=np.array(energy_weights),
             eft_train_losses=np.array([r['train_loss'] for r in ft_history]),
             eft_val_losses=np.array([r['val_loss'] for r in ft_history]),
             train_rmsd=tr['rmsd'], train_rmsd_kabsch=tr['rmsd'], train_mae=tr['mae'], train_r2=tr['r2'],
             id_val_rmsd=va['rmsd'], id_val_mae=va['mae'], id_val_r2=va['r2'],
             test_rmsd_kabsch=te['rmsd'], test_mae_single=te['mae'], test_r2_single=te['r2'],
             test_int_rmsd=te['rmsd'], test_int_mae=te['mae'], test_int_r2=te['r2'],
             test_int_avg_ms=te['avg_ms'], test_int_total_s=te['total_s'],
             y_true=test_df.E_true_kcalmol.to_numpy(), y_pred=test_df.E_pred_kcalmol.to_numpy(),
             per_rids=test_df.rid.to_numpy(dtype=str), per_rmsd_ang_kabsch=test_df.rmsd_A_kabsch.to_numpy(),
             per_abs_err_raw=test_df.mae_kcalmol.to_numpy(),
             geom_times=geom_times, energy_times=energy_times, total_times=total_times,
             geom_summary=timing_summary(geom_times), energy_summary=timing_summary(energy_times),
             total_summary=timing_summary(total_times),
             Ea_dataset=pd.read_csv(os.path.join(args.root, 'Transition1x_energies.csv'))['activation_energy_kcal'].values,
             Ea_mean_tr=float(Ea_mean_tr), Ea_std_tr=float(Ea_std_tr),
             n_train=len(train_ds), n_val=len(val_ds), n_test_internal=len(test_ds),
             best_epoch=-1 if best_epoch is None else best_epoch, **plot_arrays)
    shutil.copyfile(os.path.join(args.outdir, 'plots_and_timing_data.npz'), os.path.join(args.outdir, 'organics_data.npz'))
    for label, metrics in [('Train', tr), ('Validation (both directions)', va),
                           ('Validation (forward)', final_metrics['validation_forward']), ('TEST (Internal)', te)]:
        print(f"{label} RMSD (Kabsch): {metrics['rmsd']:.4f} Å, MAE: {metrics['mae']:.4f} kcal/mol, R²: {metrics['r2']:.4f}")
    print("\nDirection-specific test metrics:")
    print(direction_summary.to_string(index=False))
    print(f"[Timing per reaction] geometry median {np.median(geom_times)*1000:.1f} ms | energy median {np.median(energy_times)*1000:.1f} ms | total median {np.median(total_times)*1000:.1f} ms")
    print(f"Saved all outputs to: {args.outdir}")
    print('Total runtime: %.2f s' % (time.time() - t_py_start))
