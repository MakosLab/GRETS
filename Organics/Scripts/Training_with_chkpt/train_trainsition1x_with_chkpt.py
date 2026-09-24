"""Command-line training script for GRETS on Transition1x organic reactions."""

import argparse
import math
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from .dataset import ReactionTSDataset
from .models import GenerateTS
from .training import train_one_epoch, validate_one_epoch, finetune_energy_head
from .evaluate import evaluate, save_all_xyz
from .utils import _cuda_sync, kabsch_align_and_rmsd

print("Starting")
t_py_start = time.time()

if __name__ == "__main__":
    """Executres model training, validation, testing, evaluation, and prints outputs"""
    parser = argparse.ArgumentParser()
    #Arguments that can be modified in submission script
    parser.add_argument('--root', type=str, default='Transition1x_Endpoints')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--gen_layers', type=int, default=12)
    parser.add_argument('--cutoff', type=float, default=10.0)
    parser.add_argument('--rbf_dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--outdir', type=str, default='Pred') #main output directory
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--logsig_min', type=float, default=-2.0)
    parser.add_argument('--logsig_max', type=float, default=0.7)
    parser.add_argument('--sigma_reg', type=float, default=0.006)
    parser.add_argument('--energy_warmup', type=int, default=30)
    parser.add_argument('--e_ft', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--e_ft_epochs', type=int, default=30)
    parser.add_argument('--e_ft_lr', type=float, default=6e-4)
    parser.add_argument('--early_stop_patience', type=int, default=40)
    parser.add_argument('--augment_reverse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--test_mode', type=str, default='forward',
                        choices=['forward', 'reverse', 'both'])
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to an existing model checkpoint to load')
    parser.add_argument('--eval_only', action=argparse.BooleanOptionalAction, default=False,
                        help='Skip training and only evaluate the supplied checkpoint')
    args = parser.parse_args()
    if args.eval_only and args.checkpoint is None:
        parser.error('--eval_only requires --checkpoint PATH')
    #Output directories, subfolders in main output folder
    os.makedirs(args.outdir, exist_ok=True)
    xyz_outdir = os.path.join(args.outdir, "xyz")
    ckpt_outdir = os.path.join(args.outdir, "checkpoints")
    metrics_outdir = os.path.join(args.outdir, "metrics")
    os.makedirs(xyz_outdir, exist_ok=True)
    os.makedirs(ckpt_outdir, exist_ok=True)
    os.makedirs(metrics_outdir, exist_ok=True)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    #load dataset and make graphs
    dataset = ReactionTSDataset(
        args.root,
        edge_cutoff=args.cutoff,
        edge_rbf_dim=args.rbf_dim,
        augment_reverse=args.augment_reverse
    )
    #Track parent reaction of each directional example
    #Keeps fwd and rev graphs of same reaction in the same split
    #Data leakage = bad
    base_keys, is_fwd, fwd_idx_for_base, fwd_Ea = [], [], {}, {}
    for i, d in enumerate(dataset.data_list):
        base = (
            d.rid[:-4]
            if d.rid.endswith("_rev")
            else d.rid
        )
        base_keys.append(base)
        is_fwd.append(d.group == "fwd")
        if d.group == "fwd":
            fwd_idx_for_base[base] = i
            fwd_Ea[base] = d.Ea_raw
    uniq_bases = sorted(fwd_idx_for_base.keys())
    fwd_Ea_array = np.array([
        fwd_Ea[b]
        for b in uniq_bases])
    #Stratify fwd barriers so all splits cover comparable energy ranges
    Ea_bins_pairs = pd.qcut(fwd_Ea_array, q=10, labels=False, duplicates='drop')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
    train_val_pair_idx, test_pair_idx = next(sss.split(np.zeros(len(uniq_bases)), Ea_bins_pairs))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1 / 9, random_state=0)
    train_pair_rel, val_pair_rel = next(
        sss2.split(
            np.zeros(len(train_val_pair_idx)),
            Ea_bins_pairs[train_val_pair_idx]))
    train_pair_idx = train_val_pair_idx[train_pair_rel]
    val_pair_idx = train_val_pair_idx[val_pair_rel]
    train_bases = set(
        uniq_bases[i]
        for i in train_pair_idx
    )
    val_bases = set(
        uniq_bases[i]
        for i in val_pair_idx
    )
    test_bases = set(
        uniq_bases[i]
        for i in test_pair_idx
    )
    train_idx, val_idx, test_idx = [], [], []
    for i, base in enumerate(base_keys):
        if base in train_bases:
            train_idx.append(i)
        elif base in val_bases:
            val_idx.append(i)
        elif base in test_bases:
            if args.test_mode == "forward":
                if is_fwd[i]:
                    test_idx.append(i)
            elif args.test_mode == "reverse":
                if not is_fwd[i]:
                    test_idx.append(i)
            elif args.test_mode == "both":
                test_idx.append(i)
    #Normalization stats from training ONLY, leakage = bad
    Ea_train = np.array([
        dataset.data_list[i].Ea_raw
        for i in train_idx
    ])
    Er_train = np.array([
        dataset.data_list[i].Er_raw
        for i in train_idx
    ])
    Ep_train = np.array([
        dataset.data_list[i].Ep_raw
        for i in train_idx
    ])
    dE_train = Ep_train - Er_train
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr = (
        Ea_train.std()
        if Ea_train.std() > 0
        else 1e-8
    )
    dE_mean_tr = dE_train.mean()
    dE_std_tr = (
        dE_train.std()
        if dE_train.std() > 0
        else 1e-8
    )
    dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    test_ds = Subset(dataset, test_idx)
    #Test batches contain one rxn because rmsd and .xyz are per graph
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)
    test_loader = DataLoader(test_ds, batch_size=1)
    #Model construction
    model = GenerateTS(
        hidden_dim=args.hidden,
        gen_layers=args.gen_layers,
        rbf_dim=args.rbf_dim,
        cutoff=args.cutoff,
        dropout=args.dropout,
        logsig_min=args.logsig_min,
        logsig_max=args.logsig_max
    ).to(device)
    train_losses, val_losses = [], []
    #Checkpoint evaluation
    if args.eval_only:
        print(f"Loading checkpoint: {args.checkpoint}")
        try:
            sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
        except TypeError:
            sd = torch.load(args.checkpoint, map_location=device)
        # Support both plain state_dict checkpoints and wrapped checkpoints.
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        elif isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd)
        print("Checkpoint loaded successfully. Skipping training.")

    else:
    #Model training
        for p in model.energy_head.parameters():
            p.requires_grad_(False)
        energy_params = list(model.energy_head.parameters())
        geom_params = [
            p for n, p in model.named_parameters()
            if not n.startswith("energy_head")]
        optimizer = Adam([
            {
                "params": geom_params,
                "lr": args.lr,
                "weight_decay": 1e-5
            },
            {
                "params": energy_params,
                "lr": args.lr * 0.1,
                "weight_decay": 1e-5
            },])
        steps_per_epoch = max(1, len(train_loader))
        scheduler = OneCycleLR(
            optimizer,
            max_lr=3e-4,
            steps_per_epoch=steps_per_epoch,
            epochs=args.epochs,
            pct_start=0.1
        )
        best_val = float('inf')
        best_path = os.path.join(args.outdir, 'best_model.pt')
        patience = int(args.early_stop_patience)
        no_improve = 0
        for epoch in range(
            1,
            args.epochs + 1
        ):
            if epoch == args.energy_warmup + 1:
                for p in model.energy_head.parameters():
                    p.requires_grad_(True)
            e_w = (
                0.02
                if epoch <= args.energy_warmup
                else 0.02 + 0.16 * min(1.0, (epoch - args.energy_warmup) / 50.0))
            for p in geom_params:
                p.requires_grad_(True)
            tl = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                e_w=e_w,
                reactive_atom_weight=3.0,
                dist_w=0.05,
                geom_ref_w=0.75,
                grad_clip=args.grad_clip,
                sigma_reg=args.sigma_reg
            )
            vl = validate_one_epoch(
                model,
                val_loader,
                device,
                e_w=e_w,
                reactive_atom_weight=3.0,
                dist_w=0.05,
                geom_ref_w=0.75,
                sigma_reg=args.sigma_reg
            )
            train_losses.append(float(tl))
            val_losses.append(float(vl))
            improved = (vl < best_val and not math.isnan(vl))
            if epoch == 1 and not os.path.isfile(best_path):
                torch.save(model.state_dict(), best_path)
                best_val = vl
                no_improve = 0
            elif improved:
                best_val = vl
                torch.save(model.state_dict(), best_path)
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train Loss {tl:.4f} | "
                    f"Val Loss {vl:.4f} | "
                    f"Best {best_val:.4f} | "
                    f"e_w {e_w:.3f}"
                )
            if no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best val {best_val:.4f})")
                break
        if os.path.isfile(best_path):
            try:
                sd = torch.load(
                    best_path,
                    map_location=device,
                    weights_only=True)
                model.load_state_dict(sd)
            except TypeError:
                model.load_state_dict(
                    torch.load(
                        best_path,
                        map_location=device))
        else:
            print("Warning: no best checkpoint saved; using final weights.")
        if args.e_ft:
            print("[E-FT] Starting energy-only fine-tune...")
            finetune_energy_head(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.e_ft_epochs,
                lr=args.e_ft_lr,
                sigma_reg=args.sigma_reg
            )
            torch.save(
                model.state_dict(),
                os.path.join(
                    args.outdir,
                    'best_model_after_eft.pt'))
            print("[E-FT] Done. Saved best energy-head weights.")
    tr_r, tr_e, tr_r2 = evaluate(model, train_loader, device)
    te_r, te_e, te_r2 = evaluate(model, test_loader, device)
    model.eval()
    te_y, te_p = [], []
    per_rids, per_rmsd, per_abs_err = [], [], []
    geom_times, energy_times, total_times = [], [], []
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            with _cuda_sync():
                t0 = time.perf_counter()
                h, ts0, static = model.gen(
                    data.atom_types,
                    data.initial_ts_coords,
                    data.posR,
                    data.posP,
                    data.edge_index,
                    data.edge_attr
                )
                t1 = time.perf_counter()
            geom_t = t1 - t0
            rmsd = kabsch_align_and_rmsd(ts0, data.true_ts_coords)
            dE_feat = (data.true_dE_norm.unsqueeze(1))
            with _cuda_sync():
                t2 = time.perf_counter()
                mu, _ = model.energy_head(
                    h,
                    ts0,
                    data.edge_index,
                    static,
                    dE_feat,
                    data.batch,
                    cutoff=model.gen.cutoff
                )
                t3 = time.perf_counter()
            energy_t = t3 - t2
            total_t = t3 - t0
            Ea_pred = (mu * data.Ea_std + data.Ea_mean).cpu().numpy()
            Ea_true = (data.true_Ea_norm * data.Ea_std + data.Ea_mean).cpu().numpy()
            rid = data.rid
            te_y.extend(Ea_true.tolist())
            te_p.extend(Ea_pred.tolist())
            per_rids.append(rid)
            per_rmsd.append(rmsd)
            per_abs_err.append(abs(Ea_true.item() - Ea_pred.item()))
            geom_times.append(geom_t)
            energy_times.append(energy_t)
            total_times.append(total_t)
    te_mae = float(np.mean(np.abs(np.array(te_y) - np.array(te_p))))
    te_y_arr = np.array(te_y)
    te_p_arr = np.array(te_p)
    ss_res = np.sum((te_y_arr - te_p_arr) ** 2)
    ss_tot = np.sum((te_y_arr - np.mean(te_y_arr)) ** 2)
    te_r2_final = (
        1 - ss_res / ss_tot
        if ss_tot > 0
        else float('nan'))
    per_df = pd.DataFrame({
        'reaction_number': per_rids,
        'rmsd_ang_kabsch': per_rmsd,
        'abs_error_raw_kcal': per_abs_err,
        'Ea_true_kcal': te_y,
        'Ea_pred_kcal': te_p,
        't_geom_s': geom_times,
        't_energy_s': energy_times,
        't_total_s': total_times,
    })
    per_df["direction"] = per_df["reaction_number"].apply(
        lambda x: "reverse"
        if str(x).endswith("_rev")
        else "forward"
    )
    direction_summary = (
        per_df.groupby("direction")
        .agg(
            n=("reaction_number", "count"),
            mean_rmsd_ang_kabsch=("rmsd_ang_kabsch", "mean"),
            median_rmsd_ang_kabsch=("rmsd_ang_kabsch", "median"),
            mean_abs_error_kcal=("abs_error_raw_kcal", "mean"),
            median_abs_error_kcal=("abs_error_raw_kcal", "median"),
        )
        .reset_index())
    per_csv_path = os.path.join(args.outdir, 'test_per_reaction_metrics.csv')
    per_df.to_csv(per_csv_path, index=False)
    direction_csv_path = os.path.join(args.outdir, "test_direction_summary.csv")
    direction_summary.to_csv(direction_csv_path, index=False)
    def _summ(a):
        a = np.array(a)
        return dict(
            median=float(np.median(a)),
            mean=float(np.mean(a)),
            p90=float(np.percentile(a, 90)),
            p95=float(np.percentile(a, 95))
        )
    geom_s = _summ(geom_times)
    ener_s = _summ(energy_times)
    totl_s = _summ(total_times)
    df_en = pd.read_csv(
        os.path.join(args.root,'Transition1x_energies.csv'), dtype={'reaction_number': str})
    Ea_dataset = (df_en['activation_energy_kcal'].values)
    np.savez(
        os.path.join(
            args.outdir,
            'plots_and_timing_data.npz'
        ),
        train_losses=np.array(train_losses),
        val_losses=np.array(val_losses),
        train_rmsd_kabsch=float(tr_r),
        train_mae=float(tr_e),
        test_rmsd_kabsch=float(te_r),
        test_mae_single=float(te_mae),
        test_r2_single=float(te_r2_final),
        y_true=np.array(te_y),
        y_pred=np.array(te_p),
        per_rids=np.array(per_rids),
        per_rmsd_ang_kabsch=np.array(per_rmsd),
        per_abs_err_raw=np.array(per_abs_err),
        geom_times=np.array(geom_times),
        energy_times=np.array(energy_times),
        total_times=np.array(total_times),
        geom_summary=np.array([
            geom_s['median'],
            geom_s['mean'],
            geom_s['p90'],
            geom_s['p95']
        ]),
        energy_summary=np.array([
            ener_s['median'],
            ener_s['mean'],
            ener_s['p90'],
            ener_s['p95']
        ]),
        total_summary=np.array([
            totl_s['median'],
            totl_s['mean'],
            totl_s['p90'],
            totl_s['p95']
        ]),
        Ea_dataset=Ea_dataset,
        Ea_mean_tr=float(Ea_mean_tr),
        Ea_std_tr=float(Ea_std_tr),
        dE_mean_tr=float(dE_mean_tr),
        dE_std_tr=float(dE_std_tr)
    )
    save_all_xyz(model, test_loader, device, prefix=os.path.join(xyz_outdir, "ts_"))
    print(
        f"Train (Kabsch) RMSD: "
        f"{tr_r:.4f} Å, "
        f"MAE: {tr_e:.4f} kcal/mol, "
        f"R²: {tr_r2:.4f}")
    print(
        f"Test  (Kabsch) RMSD: "
        f"{te_r:.4f} Å, "
        f"MAE: {te_mae:.4f} kcal/mol, "
        f"R²: {te_r2_final:.4f}")
    print("\nDirection-specific test metrics:")
    print(direction_summary.to_string(index=False))
    print(
        f"Saved direction summary to: "
        f"{direction_csv_path}")
    print(
        f"[Timing per reaction] "
        f"geometry median "
        f"{geom_s['median'] * 1000:.1f} ms | "
        f"energy median "
        f"{ener_s['median'] * 1000:.1f} ms | "
        f"total median "
        f"{totl_s['median'] * 1000:.1f} ms")
    print(
        f"Saved per-reaction metrics to: "
        f"{per_csv_path}")

    print("Total runtime: %.2f s" % (time.time() - t_py_start))
