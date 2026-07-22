"""Dataset and graph construction utilities for Transition1x reactions."""

import os
import torch
import pandas as pd
from ase.io import read
from torch.utils.data import Dataset
from torch_geometric.data import Data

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
            try: #follows t1x naming conventions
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