"""Training and fine-tuning routines for GRETS organic reaction models."""

import math
import torch
import torch.nn.functional as F
from torch.optim import Adam
from .utils import _safe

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
