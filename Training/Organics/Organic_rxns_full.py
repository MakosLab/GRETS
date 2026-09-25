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
    Edge features: RBF encondings of midpoint, reactant, and product plus bond break/form flags.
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
        df = df[df["activation_energy_kcal"] < 180.0].copy() #only keeps reactions with Ea < 180kcal/mol
        Ea_vals = df["activation_energy_kcal"].values
        Er_vals = df["reactant_energy_kcal"].values
        Ep_vals = df["product_energy_kcal"].values
        self.Ea_mean, self.Ea_std = Ea_vals.mean(), Ea_vals.std() if Ea_vals.std() > 0 else 1e-8
        dE_vals = Ep_vals - Er_vals
        self.dE_mean, self.dE_std = dE_vals.mean(), dE_vals.std() if dE_vals.std() > 0 else 1e-8
        self.data_list, self.raw_Ea = [], []
        def make_example(rid, cr, cp, cts, z, Ea, Er, Ep, forward=True):
            """Create one forward or reverse from reaction triplet"""
            dE = Ep - Er
            if forward:
                posR = cr
                posP = cp
                Er_use = Er
                Ep_use = Ep
                Ea_use = Ea
                dE_use = dE
                group = "fwd"
                rid_use = f"{rid}"
            else:
                posR = cp
                posP = cr
                Er_use = Ep
                Ep_use = Er
                Ea_use = Ea - dE
                dE_use = -dE
                group = "rev"
                rid_use = f"{rid}_rev"
            if self.use_biased_midpoint:
                if abs(dE_use) <= self.dE_close:
                    w = 0.5
                else:
                    w = self.w_low if dE_use < 0 else self.w_high
            else:
                w = 0.5
            c0 = (1.0 - w) * posR + w * posP #midpoint coordinates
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
                true_dE_norm=torch.tensor((dE_use - self.dE_mean) / self.dE_std, dtype=torch.float),
            )
            d.posR, d.posP = posR, posP
            d.edge_change = ((rc_break + rc_form).squeeze(1) > 0)
            d.num_nodes = z.size(0)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std
            d.rid = rid_use
            d.group = group
            d.Ea_raw = float(Ea_use)
            d.Er_raw = float(Er_use)
            d.Ep_raw = float(Ep_use)
            return d, Ea_use
        for row in df.itertuples(index=False):
            rid = row.reaction_number
            Ea = float(row.activation_energy_kcal)
            Er = float(row.reactant_energy_kcal)
            Ep = float(row.product_energy_kcal)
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

    def set_stats(self, Ea_mean, Ea_std, dE_mean, dE_std):
        """Apply training set normalization statistics to each graph"""
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        self.dE_mean, self.dE_std = float(dE_mean), float(dE_std if dE_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d.Ea_raw - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            de_raw = d.Ep_raw - d.Er_raw
            d.true_dE_norm = torch.tensor((de_raw - self.dE_mean) / self.dE_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std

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
    """Endcode current TS, reactant, and product plis reaction flags"""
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
    """Predict normalized barrier mean and log variance from gen TS"""
    def __init__(self, hidden_dim=256, rbf_dim=32, cutoff=10.0, layers=4,
                 dropout=0.3, logsig_min=-2.0, logsig_max=0.7,
                 edge_drop=0.15, msg_drop=0.10):
        super().__init__()
        self.hidden_dim, self.rbf_dim, self.cutoff = hidden_dim, rbf_dim, cutoff
        self.logsig_min, self.logsig_max = float(logsig_min), float(logsig_max)
        self.edge_drop = float(edge_drop)
        self.msg_drop = nn.Dropout(float(msg_drop))
        self.node_in = nn.Sequential(
            nn.Linear(hidden_dim + 1 + 1, hidden_dim), nn.SiLU(), nn.Dropout(dropout)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(rbf_dim + 2, hidden_dim),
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
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1)
        )

    def _rbf(self, d, cutoff, dim):
        centers = torch.linspace(0, cutoff, dim, device=d.device)
        w = torch.clamp(centers[1] - centers[0], min=1e-4)
        return torch.exp(-((d - centers) ** 2) / (2 * w * w))

    def forward(self, h_TS, x_TS, edge_index, static_flags, dE_feat, batch, cutoff=None):
        if cutoff is None: cutoff = self.cutoff
        r, c = edge_index
        dTS = torch.linalg.norm(
            x_TS[r] - x_TS[c], dim=1, keepdim=True
        ).clamp(1e-6, cutoff + 5.0)
        rbf_TS = self._rbf(dTS, cutoff, self.rbf_dim)
        e = self.edge_mlp(torch.cat([rbf_TS, static_flags], dim=1))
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
        dE_node = dE_feat[batch]
        x = self.node_in(torch.cat([h_TS, dE_node, rr_node], dim=1))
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
        mu = self.readout(g).squeeze(-1)
        log_sigma = self.sigma_head(g).squeeze(-1).clamp(self.logsig_min, self.logsig_max)
        return mu, log_sigma

class GenerateTS(nn.Module):
    """Joint TS gen plus energy prediction"""
    def __init__(self, hidden_dim=256, gen_layers=6, rbf_dim=16, cutoff=10.0, dropout=0.1,
                 logsig_min=-2.0, logsig_max=0.7):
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
            layers=4,
            dropout=0.3,
            logsig_min=logsig_min,
            logsig_max=logsig_max,
            edge_drop=0.15,
            msg_drop=0.10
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
        dE_feat = data.true_dE_norm.unsqueeze(1)
        mu, log_sigma = self.energy_head(
            h, ts0, data.edge_index, static_flags, dE_feat, data.batch,
            cutoff=self.gen.cutoff
        )
        return ts0, (mu, log_sigma), h, static_flags

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    e_w=0.10, reactive_atom_weight=3.0,
                    dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0,
                    sigma_reg=6e-3):
    """Train full model for one epoch"""
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, (mu, log_sigma), h, static_flags = model(data)
        with torch.no_grad():
            ts0_jitter = ts0 + 0.03 * torch.randn_like(ts0)
        dE_feat = data.true_dE_norm.unsqueeze(1)
        mu_jit, log_sigma_jit = model.energy_head(
            h, ts0_jitter, data.edge_index, static_flags, dE_feat, data.batch,
            cutoff=model.gen.cutoff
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
        inv_var = torch.exp(-log_sigma_for_e)
        #Gaussian NLL
        loss_e = 0.5 * ((mu_for_e - y) ** 2 * inv_var + log_sigma_for_e).mean()
        loss_sigma_reg = sigma_reg * (log_sigma_for_e ** 2).mean()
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
                       dist_w=0.05, geom_ref_w=0.75, sigma_reg=6e-3):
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
            inv_var = torch.exp(-log_sigma)
            loss_e = 0.5 * ((mu - y) ** 2 * inv_var + log_sigma).mean()
            loss_sigma_reg = sigma_reg * (log_sigma ** 2).mean()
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
            rmsds.append(kabsch_align_and_rmsd(ts0, data.true_ts_coords)) #calc and append rmsd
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
                         mix_start=0.30, mix_end=0.85):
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
                dE_feat = data.true_dE_norm.unsqueeze(1)
                mu, log_sigma = model.energy_head(
                    h.detach(),
                    ts_mix_jit,
                    data.edge_index,
                    static,
                    dE_feat,
                    data.batch,
                    cutoff=model.gen.cutoff
                )
                with torch.no_grad():
                    mu_pred_only, _ = model.energy_head(
                        h.detach(),
                        ts0,
                        data.edge_index,
                        static,
                        dE_feat,
                        data.batch,
                        cutoff=model.gen.cutoff
                    )
                y = data.true_Ea_norm
                inv_var = torch.exp(-log_sigma)
                loss = (0.5 * ((mu - y) ** 2 * inv_var + log_sigma).mean() + sigma_reg * (log_sigma ** 2).mean()
                    + 0.1 * F.smooth_l1_loss(mu, mu_pred_only))
                if train:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            tot += float(loss.detach().cpu())
        return tot / max(1, len(loader))
    best = float('inf')
    best_sd = None
    for ep in range(1, epochs + 1):
        tr = step(train_loader, True, epoch_idx=ep)
        vl = step(val_loader, False, epoch_idx=ep)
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

if __name__ == "__main__":
    """Executres model training, validation, testing, evaluation, and prints outputs"""
    parser = argparse.ArgumentParser()
    #Arguments that can be modified in submission script
    parser.add_argument('--root', type=str, default='Transition1x_Endpoints')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--gen_layers', type=int, default=12)
    parser.add_argument('--cutoff', type=float, default=10.0)
    parser.add_argument('--rbf_dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--outdir', type=str, default='Pred') #main output directory
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--logsig_min', type=float, default=-2.0)
    parser.add_argument('--logsig_max', type=float, default=0.7)
    parser.add_argument('--sigma_reg', type=float, default=0.006)
    parser.add_argument('--energy_warmup', type=int, default=30)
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
    args = parser.parse_args()
    if args.eval_only and args.checkpoint is None:
        parser.error('--eval_only requires --checkpoint PATH')
    #Output directories, subfolders in main output folder
    os.makedirs(args.outdir, exist_ok=True)
    xyz_outdir = os.path.join(args.outdir, "xyz")
    ckpt_outdir = os.path.join(args.outdir, "checkpoints")
    metrics_outdir = os.path.join(args.outdir, "metrics")
    os.makedirs(xyz_outdir, exist_ok=True)
    os.makedirs(ckpt_outdir, exist_ok=True)
    os.makedirs(metrics_outdir, exist_ok=True)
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
    Er_train = np.array([
        dataset.data_list[i].Er_raw
        for i in train_idx
    ])
    Ep_train = np.array([
        dataset.data_list[i].Ep_raw
        for i in train_idx
    ])
    dE_train = Ep_train - Er_train
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr = (
        Ea_train.std()
        if Ea_train.std() > 0
        else 1e-8
    )
    dE_mean_tr = dE_train.mean()
    dE_std_tr = (
        dE_train.std()
        if dE_train.std() > 0
        else 1e-8
    )
    dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    test_ds = Subset(dataset, test_idx)
    #Test batches contain one rxn because rmsd and .xyz are per graph
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)
    test_loader = DataLoader(test_ds, batch_size=1)
    #Model construction
    model = GenerateTS(
        hidden_dim=args.hidden,
        gen_layers=args.gen_layers,
        rbf_dim=args.rbf_dim,
        cutoff=args.cutoff,
        dropout=args.dropout,
        logsig_min=args.logsig_min,
        logsig_max=args.logsig_max
    ).to(device)
    train_losses, val_losses = [], []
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
                "weight_decay": 1e-5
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
                else 0.02 + 0.16 * min(1.0, (epoch - args.energy_warmup) / 50.0))
            for p in geom_params:
                p.requires_grad_(True)
            tl = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                e_w=e_w,
                reactive_atom_weight=3.0,
                dist_w=0.05,
                geom_ref_w=0.75,
                grad_clip=args.grad_clip,
                sigma_reg=args.sigma_reg
            )
            vl = validate_one_epoch(
                model,
                val_loader,
                device,
                e_w=e_w,
                reactive_atom_weight=3.0,
                dist_w=0.05,
                geom_ref_w=0.75,
                sigma_reg=args.sigma_reg
            )
            train_losses.append(float(tl))
            val_losses.append(float(vl))
            improved = (vl < best_val and not math.isnan(vl))
            if epoch == 1 and not os.path.isfile(best_path):
                torch.save(model.state_dict(), best_path)
                best_val = vl
                no_improve = 0
            elif improved:
                best_val = vl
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
            if no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best val {best_val:.4f})")
                break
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
            print("Warning: no best checkpoint saved; using final weights.")
        if args.e_ft:
            print("[E-FT] Starting energy-only fine-tune...")
            finetune_energy_head(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.e_ft_epochs,
                lr=args.e_ft_lr,
                sigma_reg=args.sigma_reg
            )
            torch.save(
                model.state_dict(),
                os.path.join(
                    args.outdir,
                    'best_model_after_eft.pt'))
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
                h, ts0, static = model.gen(
                    data.atom_types,
                    data.initial_ts_coords,
                    data.posR,
                    data.posP,
                    data.edge_index,
                    data.edge_attr
                )
                t1 = time.perf_counter()
            geom_t = t1 - t0
            rmsd = kabsch_align_and_rmsd(ts0, data.true_ts_coords)
            dE_feat = (data.true_dE_norm.unsqueeze(1))
            with _cuda_sync():
                t2 = time.perf_counter()
                mu, _ = model.energy_head(
                    h,
                    ts0,
                    data.edge_index,
                    static,
                    dE_feat,
                    data.batch,
                    cutoff=model.gen.cutoff
                )
                t3 = time.perf_counter()
            energy_t = t3 - t2
            total_t = t3 - t0
            Ea_pred = (mu * data.Ea_std + data.Ea_mean).cpu().numpy()
            Ea_true = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).cpu().numpy()
            rid = data.rid
            te_y.extend(Ea_true.tolist())
            te_p.extend(Ea_pred.tolist())
            per_rids.append(rid)
            per_rmsd.append(rmsd)
            per_abs_err.append(abs(Ea_true.item() - Ea_pred.item()))
            geom_times.append(geom_t)
            energy_times.append(energy_t)
            total_times.append(total_t)
    te_mae = float(np.mean(np.abs(np.array(te_y) - np.array(te_p))))
    te_y_arr = np.array(te_y)
    te_p_arr = np.array(te_p)
    ss_res = np.sum((te_y_arr - te_p_arr) ** 2)
    ss_tot = np.sum((te_y_arr - np.mean(te_y_arr)) ** 2)
    te_r2_final = (
        1 - ss_res / ss_tot
        if ss_tot > 0
        else float('nan'))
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
        lambda x: "reverse"
        if str(x).endswith("_rev")
        else "forward"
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
        .reset_index())
    per_csv_path = os.path.join(args.outdir, 'test_per_reaction_metrics.csv')
    per_df.to_csv(per_csv_path, index=False)
    direction_csv_path = os.path.join(args.outdir, "test_direction_summary.csv")
    direction_summary.to_csv(direction_csv_path, index=False)
    def _summ(a):
        a = np.array(a)
        return dict(
            median=float(np.median(a)),
            mean=float(np.mean(a)),
            p90=float(np.percentile(a, 90)),
            p95=float(np.percentile(a, 95))
        )
    geom_s = _summ(geom_times)
    ener_s = _summ(energy_times)
    totl_s = _summ(total_times)
    df_en = pd.read_csv(
        os.path.join(args.root,'Transition1x_energies.csv'), dtype={'reaction_number': str})
    Ea_dataset = (df_en['activation_energy_kcal'].values)
    np.savez(
        os.path.join(
            args.outdir,
            'plots_and_timing_data.npz'
        ),
        train_losses=np.array(train_losses),
        val_losses=np.array(val_losses),
        train_rmsd_kabsch=float(tr_r),
        train_mae=float(tr_e),
        test_rmsd_kabsch=float(te_r),
        test_mae_single=float(te_mae),
        test_r2_single=float(te_r2_final),
        y_true=np.array(te_y),
        y_pred=np.array(te_p),
        per_rids=np.array(per_rids),
        per_rmsd_ang_kabsch=np.array(per_rmsd),
        per_abs_err_raw=np.array(per_abs_err),
        geom_times=np.array(geom_times),
        energy_times=np.array(energy_times),
        total_times=np.array(total_times),
        geom_summary=np.array([
            geom_s['median'],
            geom_s['mean'],
            geom_s['p90'],
            geom_s['p95']
        ]),
        energy_summary=np.array([
            ener_s['median'],
            ener_s['mean'],
            ener_s['p90'],
            ener_s['p95']
        ]),
        total_summary=np.array([
            totl_s['median'],
            totl_s['mean'],
            totl_s['p90'],
            totl_s['p95']
        ]),
        Ea_dataset=Ea_dataset,
        Ea_mean_tr=float(Ea_mean_tr),
        Ea_std_tr=float(Ea_std_tr),
        dE_mean_tr=float(dE_mean_tr),
        dE_std_tr=float(dE_std_tr)
    )
    save_all_xyz(model, test_loader, device, prefix=os.path.join(xyz_outdir, "ts_"))
    print(
        f"Train (Kabsch) RMSD: "
        f"{tr_r:.4f} Å, "
        f"MAE: {tr_e:.4f} kcal/mol, "
        f"R²: {tr_r2:.4f}")
    print(
        f"Test  (Kabsch) RMSD: "
        f"{te_r:.4f} Å, "
        f"MAE: {te_mae:.4f} kcal/mol, "
        f"R²: {te_r2_final:.4f}")
    print("\nDirection-specific test metrics:")
    print(direction_summary.to_string(index=False))
    print(
        f"Saved direction summary to: "
        f"{direction_csv_path}")
    print(
        f"[Timing per reaction] "
        f"geometry median "
        f"{geom_s['median'] * 1000:.1f} ms | "
        f"energy median "
        f"{ener_s['median'] * 1000:.1f} ms | "
        f"total median "
        f"{totl_s['median'] * 1000:.1f} ms")
    print(
        f"Saved per-reaction metrics to: "
        f"{per_csv_path}")

    print("Total runtime: %.2f s" % (time.time() - t_py_start))
