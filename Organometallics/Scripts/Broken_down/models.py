"""Model definitions for GRETS organometallic reaction prediction."""

import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv, global_mean_pool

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