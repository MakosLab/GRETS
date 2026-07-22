"""Evaluation, timing, and XYZ export utilities for GRETS organometallic models."""

import time
import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.io import write

from .utils import kabsch_align, kabsch_rmsds_batch

def evaluate(model, loader, device):
    """
    Evaluates model performance using RMSD, MAE, and R^2.
    """
    model.eval()
    rmsds, maes = [], []
    preds, trues = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            _, tsK, E_out = model(data)
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(tsK, data.true_ts_coords, data.batch))
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist())
            preds.extend(E_p.tolist()); trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan')
    mae_avg  = float(np.mean(maes))  if maes  else float('nan')
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    return rmsd_avg, mae_avg, r2

def evaluate_with_timing(model, loader, device):
    """
    Evaluate model accuracy and inference time
    """
    model.eval()
    rmsds, maes, preds, trues, times = [], [], [], [], []
    with torch.no_grad():
        for _ in range(2):
            for d in loader:
                d = d.to(device)
                _ = model(d)
                break
        for data in loader:
            data = data.to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, tsK, E_out = model(data)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0))
            E_mu, _ = E_out
            rmsds.extend(kabsch_rmsds_batch(tsK, data.true_ts_coords, data.batch))
            E_p = (E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            E_t = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()
            maes.extend(np.abs(E_p - E_t).tolist())
            preds.extend(E_p.tolist()); trues.extend(E_t.tolist())
    rmsd_avg = float(np.mean(rmsds)) if rmsds else float('nan')
    mae_avg  = float(np.mean(maes))  if maes  else float('nan')
    ss_res = float(np.sum((np.array(trues) - np.array(preds))**2))
    ss_tot = float(np.sum((np.array(trues) - np.mean(trues))**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    avg_ms = 1000.0 * (np.mean(times) if times else float('nan'))
    total_s = float(np.sum(times)) if times else float('nan')
    return rmsd_avg, mae_avg, r2, avg_ms, total_s, times

def evaluate_with_details(model, loader, device, save_xyz_prefix=None, per_sample_times=None, csv_path=None):
    """
    Saves evaluation details to .csv
    """
    model.eval()
    rows = []
    t_iter = iter(per_sample_times) if per_sample_times is not None else None
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            _, tsK, E_out = model(data)
            E_mu, _ = E_out
            rid = data.rid if isinstance(data.rid, str) else data.rid[0]
            n_atoms = int(data.true_ts_coords.shape[0])
            _, rmsd = kabsch_align(data.true_ts_coords, tsK)
            E_pred = float((E_mu * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            E_true = float((data.true_Ea_norm * data.Ea_std + data.Ea_mean).detach().cpu().numpy().ravel()[0])
            mae = abs(E_true - E_pred)
            row = {
                "rid": rid,
                "n_atoms": n_atoms,
                "rmsd_A_kabsch": rmsd,
                "E_pred_kcalmol": E_pred,
                "E_true_kcalmol": E_true,
                "mae_kcalmol": mae
            }
            if t_iter is not None:
                row["inference_ms"] = 1000.0 * next(t_iter)
            rows.append(row)
            if save_xyz_prefix is not None:
                nums = data.atom_types.cpu().numpy()
                coords = tsK.cpu().numpy()
                atoms = Atoms(numbers=nums, positions=coords)
                write(f"{save_xyz_prefix}{rid}.xyz", atoms)
    if csv_path is not None:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    return rows

def save_all_xyz(m, loader, device, prefix="Folder/ts_"):
    """
    Saves all predicted TSs as .xyz files.
    """
    m.eval()
    with torch.no_grad():
        for d in loader:
            d = d.to(device)
            _, tsK, _ = m(d)
            nums = d.atom_types.cpu().numpy()
            coords = tsK.cpu().numpy()
            rid = d.rid
            atoms = Atoms(numbers=nums, positions=coords)
            write(f"{prefix}{rid}.xyz", atoms)
