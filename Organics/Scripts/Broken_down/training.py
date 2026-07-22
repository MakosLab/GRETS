"""Training and fine-tuning routines for GRETS organic reaction models."""

import math
import torch
import torch.nn.functional as F
from torch.optim import Adam
from .utils import _safe

def pairwise_rank_loss(mu, y, margin=0.25, max_pairs=8192, hard_frac=0.5, tie_eps=0.05):
    """
    Computes pairwise ranking loss for activation barrier prediction
    """
    B = mu.shape[0]
    if B < 2:
        return mu.sum() * 0.0
    idx = torch.combinations(torch.arange(B, device=mu.device), r=2)
    if idx.numel() == 0:
        return mu.sum() * 0.0
    i, j = idx[:, 0], idx[:, 1]
    yi, yj = y[i], y[j]
    mui, muj = mu[i], mu[j]
    keep = (yi - yj).abs() > tie_eps
    if not keep.any():
        return mu.sum() * 0.0
    i, j = i[keep], j[keep]
    yi, yj = yi[keep], yj[keep]
    mui, muj = mui[keep], muj[keep]
    sgn = torch.sign(yi - yj)
    viol = F.relu(margin - sgn * (mui - muj))
    P = viol.numel()
    if P <= max_pairs:
        return viol.mean()
    k_hard = int(hard_frac * max_pairs)
    k_rand = max_pairs - k_hard
    hard_idx = torch.topk(viol, k_hard, largest=True).indices if k_hard > 0 else torch.tensor([], device=mu.device, dtype=torch.long)
    rand_idx = torch.randint(0, P, (k_rand,), device=mu.device) if k_rand > 0 else torch.tensor([], device=mu.device, dtype=torch.long)
    sel = torch.cat([hard_idx, rand_idx], dim=0)
    return viol[sel].mean()

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    aux_w=0.1, e_w=0.10, reactive_atom_weight=3.0,
                    dist_w=0.05, geom_ref_w=0.75, grad_clip=1.0,
                    use_saddle=True, saddle_stationary_w=0.06, saddle_negcurv_w=0.0, saddle_after=30, epoch=1,
                    sigma_reg=6e-3, rank_w=0.25, rank_margin=0.25, rank_pairs=8192):
                        """
                        Model training component
                        """
    model.train()
    total_loss = 0.0
    for data in loader:
        data = data.to(device)
        ts0, tsK, (mu, log_sigma), h_ref, static_flags = model(data)
        with torch.no_grad():
            tsK_jitter = tsK + 0.03 * torch.randn_like(tsK)
        dE_feat = data.true_dE_norm.unsqueeze(1)
        mu_jit, log_sigma_jit = model.energy_head(
            h_ref, tsK_jitter, data.edge_index, static_flags, dE_feat, data.batch,
            cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP
        )
        mu_for_e, log_sigma_for_e = mu_jit, log_sigma_jit
        loss_saddle = tsK.sum()*0.0
        if use_saddle and (epoch > saddle_after): #saddle point loss
            phase = min(1.0, max(0.0, (epoch - saddle_after) / 50.0))
            s_w = saddle_stationary_w * phase; n_w = saddle_negcurv_w * phase 
            grad_E = torch.autograd.grad(mu.sum(), tsK, create_graph=True, retain_graph=True)[0]
            v = data.delta_rp.clone(); bn = data.batch; G = int(bn.max().item()) + 1
            for g in range(G):
                idx = (bn == g); norm = v[idx].pow(2).sum().sqrt() + 1e-8; v[idx] = v[idx] / norm
            gv = (grad_E * v).sum(); hvp = torch.autograd.grad(gv, tsK, create_graph=True)[0]
            vHv = (hvp * v).sum(dim=-1).mean()
            loss_saddle = s_w*(grad_E**2).sum(dim=-1).mean() + n_w*F.relu(vHv)
        edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
        r, c = data.edge_index
        reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
        if edge_change.any():
            reactive_nodes.index_fill_(0, r[edge_change], True); reactive_nodes.index_fill_(0, c[edge_change], True)
        w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
        coord_err = (tsK - data.true_ts_coords)**2
        loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
        loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
        pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1); true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
        loss_dist = _safe(F.l1_loss(pred_d, true_d))
        y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma_for_e)
        loss_e = 0.5 * ((mu_for_e - y)**2 * inv_var + log_sigma_for_e).mean()
        loss_sigma_reg = sigma_reg * (log_sigma_for_e**2).mean()
        mu_for_rank = mu_for_e.detach() if epoch <= saddle_after else mu_for_e
        loss_rank = pairwise_rank_loss(mu_for_rank, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5)
        loss = geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e + loss_saddle + loss_sigma_reg + rank_w*loss_rank
        optimizer.zero_grad(); loss.backward()
        if grad_clip and grad_clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step(); scheduler.step()
        total_loss += float(loss.detach().cpu())
    return total_loss / max(1, len(loader))

def validate_one_epoch(model, loader, device, aux_w=0.1, e_w=0.10, reactive_atom_weight=3.0, dist_w=0.05, geom_ref_w=0.75,
                       sigma_reg=6e-3, rank_w=0.25, rank_margin=0.25, rank_pairs=8192):
                       """
                       Evaluates evalidation loss for one epoch without updating weights
                       """
    model.eval(); total_loss = 0.0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            ts0, tsK, (mu, log_sigma), _, _ = model(data)
            edge_change = (data.edge_attr[:, -2:].sum(1) > 0)
            r, c = data.edge_index
            reactive_nodes = torch.zeros(tsK.size(0), device=tsK.device, dtype=torch.bool)
            if edge_change.any():
                reactive_nodes.index_fill_(0, r[edge_change], True); reactive_nodes.index_fill_(0, c[edge_change], True)
            w = torch.ones(tsK.size(0), device=tsK.device); w[reactive_nodes] = reactive_atom_weight
            coord_err = (tsK - data.true_ts_coords)**2
            loss_geom_ref = _safe((w.unsqueeze(1) * coord_err).mean())
            loss_geom_aux = _safe(F.mse_loss(ts0, data.true_ts_coords))
            pred_d = torch.linalg.norm(tsK[r] - tsK[c], dim=1); true_d = torch.linalg.norm(data.true_ts_coords[r] - data.true_ts_coords[c], dim=1)
            loss_dist = _safe(F.l1_loss(pred_d, true_d))
            y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma)
            loss_e = 0.5 * ((mu - y)**2 * inv_var + log_sigma).mean()
            loss_sigma_reg = sigma_reg * (log_sigma**2).mean()
            loss_rank = pairwise_rank_loss(mu, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5)
            total_loss += float((geom_ref_w*loss_geom_ref + aux_w*loss_geom_aux + dist_w*loss_dist + e_w*loss_e + loss_sigma_reg + 0.5*rank_w*loss_rank).detach().cpu())
    return total_loss / max(1, len(loader))

def finetune_energy_head(model, train_loader, val_loader, device,
                         epochs=30, lr=6e-4, sigma_reg=6e-3,
                         rank_w=0.25, rank_margin=0.25, rank_pairs=8192,
                         mix_start=0.30, mix_end=0.85):
                         """
                         Fine tunes energy head only, generator and refiner frozen during.
                         """
    for n,p in model.named_parameters():
        if not n.startswith('energy_head'): p.requires_grad_(False)
    for p in model.energy_head.parameters(): p.requires_grad_(True)
    opt = Adam(model.energy_head.parameters(), lr=lr, weight_decay=1e-6)
    def step(loader, train=True, epoch_idx=1):
        model.train() if train else model.eval()
        tot = 0.0
        for data in loader:
            data = data.to(device)
            with torch.set_grad_enabled(train):
                h, ts0, static = model.gen(data.atom_types, data.delta_rp, data.initial_ts_coords, data.edge_index, data.edge_attr)
                h_ref, tsK = model.refiner(h, ts0, data.edge_index, static)
                t = (epoch_idx - 1) / max(1, epochs - 1); alpha = float(max(0.0, min(1.0, mix_start + (mix_end - mix_start) * t)))
                ts_mix = (1.0 - alpha) * data.true_ts_coords + alpha * tsK.detach()
                ts_mix_jit = ts_mix + (0.03 if train else 0.0) * torch.randn_like(ts_mix)
                dE_feat = data.true_dE_norm.unsqueeze(1)
                mu, log_sigma = model.energy_head(h_ref.detach(), ts_mix_jit, data.edge_index, static, dE_feat, data.batch,
                                                  cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
                with torch.no_grad():
                    mu_pred_only, _ = model.energy_head(h_ref.detach(), tsK, data.edge_index, static, dE_feat, data.batch,
                                                        cutoff=model.gen.cutoff, delta_rp=data.delta_rp, posR=data.posR, posP=data.posP)
                y = data.true_Ea_norm; inv_var = torch.exp(-log_sigma)
                loss = 0.5 * ((mu - y)**2 * inv_var + log_sigma).mean() + sigma_reg*(log_sigma**2).mean() \
                     + rank_w*pairwise_rank_loss(mu, y, margin=rank_margin, max_pairs=rank_pairs, hard_frac=0.5) \
                     + 0.1*F.smooth_l1_loss(mu, mu_pred_only)
                if train: opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach().cpu())
        return tot / max(1,len(loader))
    best = float('inf'); best_sd = None
    for ep in range(1, epochs+1):
        tr = step(train_loader, True, epoch_idx=ep); vl = step(val_loader, False, epoch_idx=ep)
        if vl < best and not math.isnan(vl):
            best = vl; best_sd = {k:v.detach().cpu().clone() for k,v in model.energy_head.state_dict().items()}
        if ep==1 or ep%10==0: print(f"[E-FT] Epoch {ep:03d} | Train {tr:.4f} | Val {vl:.4f} | Best {best:.4f}")
    if best_sd is not None: model.energy_head.load_state_dict(best_sd)
    for p in model.parameters(): p.requires_grad_(True)