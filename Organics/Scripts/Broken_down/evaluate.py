"""Evaluation and XYZ export utilities for GRETS organic reaction models."""

import numpy as np
import torch
from ase import Atoms
from ase.io import write

from .utils import kabsch_align_and_rmsd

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

def save_all_xyz(m, loader, device, prefix="Folder/ts_"):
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