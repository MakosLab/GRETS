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
