"""Dataset and graph construction utilities for organometallic reactions"""

import os
import torch
import pandas as pd
from ase.io import read
from ase.data import covalent_radii
from torch.utils.data import Dataset
from torch_geometric.data import Data
from .utils import kabsch_align, hydroform_biased_midpoint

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
    """Infer bonds from covalent radii and an adjustable distance tolerance"""
    dist = torch.cdist(positions, positions)
    z = atomic_numbers.cpu().numpy().astype(int)
    r = torch.tensor([covalent_radii[zi] if zi < len(covalent_radii) else 0.77 for zi in z],
                     dtype=positions.dtype, device=positions.device)
    thresh = scale * (r[:, None] + r[None, :]) + extra
    mask = (dist > 0) & (dist <= thresh)
    return mask

class ReactionTSDataset(Dataset):
    """Load endpoint/TS structures and convert each reaction to a PyG graph.
    Expected geometry names are <ID>_reactant.xyz, <ID>_product.xyz and <ID>_ts.xyz. 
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
            c0 = hydroform_biased_midpoint(cr, cp, dE) #biased midpoint create and store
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
                true_dE_norm=torch.tensor((dE - self.dE_mean) / max(self.dE_std, 1e-8), dtype=torch.float),
            )
            data.posR, data.posP = cr, cp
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
        """Apply training set normalization statistics to each graph"""
        self.Ea_mean, self.Ea_std = float(Ea_mean), float(Ea_std if Ea_std > 0 else 1e-8)
        self.dE_mean, self.dE_std = float(dE_mean), float(dE_std if dE_std > 0 else 1e-8)
        for d in self.data_list:
            d.true_Ea_norm = torch.tensor((d._Ea - self.Ea_mean) / self.Ea_std, dtype=torch.float)
            de_raw = d._Ep - d._Er
            d.true_dE_norm = torch.tensor((de_raw - self.dE_mean) / self.dE_std, dtype=torch.float)
            d.Ea_mean, d.Ea_std = self.Ea_mean, self.Ea_std
            d.dE_mean, d.dE_std = self.dE_mean, self.dE_std
