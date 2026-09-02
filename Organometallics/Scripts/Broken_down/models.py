"""Model definitions for GRETS organometallic reaction prediction."""

import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv, global_mean_pool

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
    """Endcode current TS, reactant, and product plus reaction flags"""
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
        hidden_dim=384,
        num_layers=12,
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
    """Predict normalized barrier mean and log variance from gen TS"""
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

class GenerateTS(nn.Module):
    """Joint TS gen plus energy prediction"""
    def __init__(self, hidden_dim=384, gen_layers=12, rbf_dim=32, cutoff=14.0, dropout=0.10):
        super().__init__()
        #TS model
        self.gen = GeneratorTransformerEGNN(
            hidden_dim=hidden_dim, num_layers=gen_layers,
            rbf_dim=rbf_dim, cutoff=cutoff, dropout=dropout
        )
        #Energy model
        self.energy_head = EnergyHead(hidden_dim=hidden_dim, rbf_dim=rbf_dim, dropout=0.30)

    def forward(self, data):
        h, ts0, static_flags = self.gen(
            data.atom_types,
            data.initial_ts_coords,
            data.posR,
            data.posP,
            data.edge_index,
            data.edge_attr,
        )
        mu, logb = self.energy_head(
            h, ts0, data.edge_index, static_flags,
            data.batch, cutoff=self.gen.cutoff)
        return ts0, (mu, logb)
