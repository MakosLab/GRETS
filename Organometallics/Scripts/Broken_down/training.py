"""Training routines for GRETS organometallic reaction models."""

import torch
import torch.nn.functional as F
from .utils import _safe

def laplace_nll(mu, logb, target):
    """
    Computes Laplace negative log likelihood loss for barrier prediction
    """
    return _safe((torch.exp(-logb) * torch.abs(target - mu) + logb).mean())

def train_one_epoch(model, loader, optimizer, scheduler, device, aux_w=0.1, e_w=0.10,
                    reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0):
    """
    Model training component
    """
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, tsK, E_out = model(data)
        E_mu, E_logb = E_out
        edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
        r, c = data.edge_index
        reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True)
            reactive_nodes.index_fill_(0, c[edge_change], True)
        w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
        coord_err = (tsK - data.true_ts_coords)**2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
        pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1)
        true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
        loss = geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e
        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, aux_w=0.1, e_w=0.10,
                       reactive_atom_weight=6.0, dist_w=0.05, geom_ref_w=0.75):
                       """
                       Evaluates evalidation loss for one epoch without updating weights
                       """
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, tsK, E_out = model(data)
            E_mu, E_logb = E_out
            edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
            r, c = data.edge_index
            reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True)
                reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
            coord_err = (tsK - data.true_ts_coords)**2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
            pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1)
            true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            loss_e = laplace_nll(E_mu, E_logb, data.true_Ea_norm)
            total_loss += float((geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e).detach().cpu())
    return total_loss / max(1, len(loader))
