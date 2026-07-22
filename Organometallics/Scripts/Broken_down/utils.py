"""Utility functions for GRETS hydroformylation models."""

import torch

def _safe(x):
    """
    Replaces NaN and infinite values, if they arise, with finite values.
    Safegaurd only
    """
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

def kabsch_align(P_ref: torch.Tensor, Q_pred: torch.Tensor):
    """
    Aligns structures to onew another using Kabsch algorithm
    """
    P_cent = P_ref - P_ref.mean(dim=0, keepdim=True)
    Q_cent = Q_pred - Q_pred.mean(dim=0, keepdim=True)
    C = Q_cent.T @ P_cent
    V, S, Wt = torch.linalg.svd(C)
    d = torch.sign(torch.det(V @ Wt))
    D = torch.diag(torch.tensor([1.0, 1.0, d.item()], device=P_ref.device, dtype=P_ref.dtype))
    R = V @ D @ Wt
    Q_rot = Q_cent @ R
    Q_aligned = Q_rot + P_ref.mean(dim=0, keepdim=True)
    rmsd = torch.sqrt(((P_cent - Q_rot) ** 2).mean()).item()
    return Q_aligned, rmsd

def find_metal_index(z: torch.Tensor):
    """
    Identifies transition-metal(s) in molecule
    """
    z = z.detach().cpu().tolist()
    metal_ranges = [
        (21, 30),  
        (39, 48),  
        (57, 80),  
    ]
    for i, zi in enumerate(z):
        for lo, hi in metal_ranges:
            if lo <= zi <= hi:
                return i
    return None

def hydroform_alpha(dE_kcalmol: float) -> float:
    """
    Returns alpha values based on the reaction energy
    """
    a = 0.5 + 0.2 * math.tanh(dE_kcalmol / 15.0)
    return float(max(0.3, min(0.7, a)))

def hydroform_biased_midpoint(cr: torch.Tensor, cp: torch.Tensor, dE_kcalmol: float) -> torch.Tensor:
    """
    Created biased midpoint using alpha found above
    """
    alpha = hydroform_alpha(dE_kcalmol)
    return (1.0 - alpha) * cr + alpha * cp

def kabsch_rmsds_batch(ts_pred, ts_true, batch):
    """
    Computes aligned RMSDs for a batch of predicted TSs
    """
    B = int(batch.max().item()) + 1
    out = []
    for g in range(B):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0: 
            continue
        _, r = kabsch_align(ts_true[idx], ts_pred[idx])
        out.append(r)
    return out
