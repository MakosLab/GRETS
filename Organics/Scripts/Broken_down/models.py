"""Model definitions for GRETS organic reaction prediction."""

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
