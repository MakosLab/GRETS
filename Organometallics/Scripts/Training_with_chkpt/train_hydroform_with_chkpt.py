"""Command-line training script for GRETS organometallic reactions"""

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
from torch.utils.data import Subset, ConcatDataset
from torch_geometric.loader import DataLoader

from .dataset import ReactionTSDataset
from .models import GenerateTS
from .training import train_one_epoch, validate_one_epoch
from .evaluate import evaluate, evaluate_with_timing, evaluate_with_details, save_all_xyz

print("Starting")
t_py_start = time.time()
#Creates output directories, names can be changed with in line commands
os.makedirs('Pred_xyz', exist_ok=True)
os.makedirs('Pred', exist_ok=True)

if __name__ == '__main__':
  """Executres model training, validation, testing, evaluation, and prints outputs"""
    parser = argparse.ArgumentParser()
  #Arguments that can be modified in submission script
    parser.add_argument('--root',  type=str,   default='Hydroform_data')
    parser.add_argument('--csv',   type=str,   default='Hydroform_energies_kcal.csv')
    parser.add_argument('--geom_dir', type=str, default='Hydroform_xyz')
    parser.add_argument('--test_root', type=str, default='Hydroform_data')
    parser.add_argument('--test_csv',  type=str, default='Hydroform_test_energies.csv')
    parser.add_argument('--test_geom_dir', type=str, default='Hydroform_test_xyz')
    parser.add_argument('--batch', type=int,   default=12)
    parser.add_argument('--epochs',type=int,   default=500)
    parser.add_argument('--lr',    type=float, default=1e-4)
    parser.add_argument('--hidden',type=int,   default=384)
    parser.add_argument('--gen_layers', type=int, default=14)
    parser.add_argument('--cutoff', type=float, default=14.0)
    parser.add_argument('--rbf_dim', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--outdir', type=str, default='0812')
    parser.add_argument('--xyz_dir', type=str, default='0812_xyz')
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--max_nbrs', type=int, default=24)
    parser.add_argument('--bond_scale', type=float, default=1.05)
    parser.add_argument('--bond_extra', type=float, default=0.30)
    parser.add_argument(
        '--pretrained',
        type=str,
        default=None,
        help='Path to pretrained GRETS state_dict or full checkpoint'
    )
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#load dataset and make graphs
    dataset = ReactionTSDataset(args.root, csv_name=args.csv, geom_dir=args.geom_dir,
                                cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)
    Ea_vals = np.array(dataset.raw_Ea)
    Ea_bins = pd.qcut(Ea_vals, q=10, labels=False, duplicates='drop')
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
    train_idx, hold_idx = next(sss1.split(np.zeros(len(Ea_bins)), Ea_bins))
    hold_bins = Ea_bins[hold_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=0)
    val_rel_idx, test_rel_idx = next(sss2.split(np.zeros(len(hold_bins)), hold_bins))
    val_idx  = np.array(hold_idx)[val_rel_idx]
    test_idx = np.array(hold_idx)[test_rel_idx]
#Normalization stats from training ONLY, leakage = bad
    Ea_train = np.array([dataset.data_list[i]._Ea for i in train_idx])
    Ea_mean_tr = Ea_train.mean()
    Ea_std_tr  = Ea_train.std() if Ea_train.std() > 0 else 1e-8
    dE_train = np.array([dataset.data_list[i]._Ep - dataset.data_list[i]._Er for i in train_idx], dtype=float)
    dE_mean_tr = float(dE_train.mean())
    dE_std_tr  = float(dE_train.std() if dE_train.std() > 0 else 1e-8)
    dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_int_ds = Subset(dataset, test_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch)
    test_int_loader = DataLoader(test_int_ds, batch_size=1, shuffle=False)
    ood_dataset = ReactionTSDataset(args.test_root, csv_name=args.test_csv, geom_dir=args.test_geom_dir,
                                    cutoff=args.cutoff, rbf_dim=args.rbf_dim,
                                    max_nbrs=args.max_nbrs, bond_scale=args.bond_scale, bond_extra=args.bond_extra)

    ood_dataset.set_stats(Ea_mean_tr, Ea_std_tr, dE_mean_tr, dE_std_tr)
    ood_loader = DataLoader(ood_dataset, batch_size=1, shuffle=False)
    combined_test = ConcatDataset([test_int_ds, ood_dataset])
    combined_loader = DataLoader(combined_test, batch_size=1, shuffle=False)
#Model construction
    model = GenerateTS(hidden_dim=args.hidden, gen_layers=args.gen_layers, rbf_dim=args.rbf_dim,
                       cutoff=args.cutoff, dropout=args.dropout).to(device)
    # Calling pretrained checkpoint, makes sure all information in chkpt is present
    if args.pretrained is not None:
        if not os.path.isfile(args.pretrained):
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {args.pretrained}"
            )
        print(f"Loading pretrained weights from: {args.pretrained}")
        try:
            checkpoint = torch.load(
                args.pretrained,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            checkpoint = torch.load(
                args.pretrained,
                map_location=device
            )
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        missing, unexpected = model.load_state_dict(
            state_dict,
            strict=False
        )
        print("Pretrained weights loaded.")
        if missing:
            print("Missing pretrained keys:")
            for k in missing:
                print(f"  {k}")
        if unexpected:
            print("Unexpected pretrained keys:")
            for k in unexpected:
                print(f"  {k}")
        if not missing and not unexpected:
            print("Checkpoint architecture matches Hydroform model exactly.")
    energy_params = list(model.energy_head.parameters())
    geom_params = [p for n, p in model.named_parameters() if not n.startswith('energy_head')]
    optimizer = Adam([
        {'params': geom_params,   'lr': args.lr,       'weight_decay': 1e-5},
        {'params': energy_params, 'lr': args.lr * 0.1, 'weight_decay': 1e-5},
    ])
    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(optimizer, max_lr=3e-4, steps_per_epoch=steps_per_epoch,
                           epochs=args.epochs, pct_start=0.1)

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.xyz_dir, exist_ok=True)
    train_losses, val_losses = [], []
    best_val = float('inf')
    best_path = os.path.join(args.outdir, 'best_model.pt')
    for epoch in range(1, args.epochs + 1):
        e_w = 0.0 if epoch <= 60 else 0.10
        for p in geom_params:
            p.requires_grad_(True)
        for p in energy_params:
            p.requires_grad_(True)
        tl = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                             e_w=e_w, reactive_atom_weight=6.0, dist_w=0.05,
                             geom_ref_w=0.75, grad_clip=args.grad_clip)
        vl = validate_one_epoch(model, val_loader, device,
                                e_w=e_w, reactive_atom_weight=6.0,
                                dist_w=0.05, geom_ref_w=0.75)
        train_losses.append(float(tl))
        val_losses.append(float(vl))
        if epoch == 1 and not os.path.isfile(best_path):
            torch.save(model.state_dict(), best_path)
        if vl < best_val and not math.isnan(vl):
            best_val = vl
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train Loss {tl:.4f} | Val Loss {vl:.4f} | Best {best_val:.4f} | e_w {e_w:.3f}")
    if os.path.isfile(best_path):
        try:
            sd = torch.load(best_path, map_location=device, weights_only=True)
            model.load_state_dict(sd)
        except TypeError:
            model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        print("Warning: no best checkpoint saved; using final weights.")
    tr_r, tr_e, tr_r2 = evaluate(model, train_loader, device)
    id_val_r, id_val_e, id_val_r2 = evaluate(model, val_loader, device)
    test_int_r, test_int_e, test_int_r2, test_int_avg_ms, test_int_total_s, test_int_times = evaluate_with_timing(
        model, test_int_loader, device
    )
    test_int_rows = evaluate_with_details(
        model, test_int_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_internal_",
        per_sample_times=test_int_times,
        csv_path=os.path.join(args.outdir, "internal_test_per_reaction_metrics.csv")
    )
    ood_r, ood_e, ood_r2, ood_avg_ms, ood_total_s, ood_times = evaluate_with_timing(model, ood_loader, device)
    ood_rows = evaluate_with_details(
        model, ood_loader, device,
        save_xyz_prefix=f"{args.xyz_dir}/ts_ood_",
        per_sample_times=ood_times,
        csv_path=os.path.join(args.outdir, "ood_per_reaction_metrics.csv")
    )
    comb_r, comb_e, comb_r2, comb_avg_ms, comb_total_s, comb_times = evaluate_with_timing(model, combined_loader, device)
    np.savez(os.path.join(args.outdir, '0812_plots_data.npz'),
             train_losses = np.array(train_losses),
             val_losses = np.array(val_losses),
             train_rmsd = float(tr_r),
             train_mae = float(tr_e),
             train_r2 = float(tr_r2),
             id_val_rmsd = float(id_val_r),
             id_val_mae = float(id_val_e),
             id_val_r2 = float(id_val_r2),
             test_int_rmsd= float(test_int_r),
             test_int_mae = float(test_int_e),
             test_int_r2 = float(test_int_r2),
             test_int_avg_ms = float(test_int_avg_ms),
             test_int_total_s= float(test_int_total_s),
             ood_rmsd = float(ood_r),
             ood_mae = float(ood_e),
             ood_r2 = float(ood_r2),
             ood_avg_ms = float(ood_avg_ms),
             ood_total_s = float(ood_total_s),
             test_combined_rmsd = float(comb_r),
             test_combined_mae = float(comb_e),
             test_combined_r2 = float(comb_r2),
             test_combined_avg_ms = float(comb_avg_ms),
             test_combined_total_s= float(comb_total_s),
             Ea_mean_tr = float(Ea_mean_tr),
             Ea_std_tr = float(Ea_std_tr),
             dE_mean_tr = float(dE_mean_tr),
             dE_std_tr  = float(dE_std_tr),
             pretrained = str(args.pretrained) if args.pretrained is not None else "scratch",
             n_train=len(train_idx), n_val=len(val_idx), n_test_internal=len(test_idx), n_test_ood=len(ood_dataset))
    print(f"ID   Train RMSD (Kabsch): {tr_r:.4f} Å, MAE: {tr_e:.4f} kcal/mol, R²: {tr_r2:.4f}")
    print(f"ID   Val   RMSD (Kabsch): {id_val_r:.4f} Å, MAE: {id_val_e:.4f} kcal/mol, R²: {id_val_r2:.4f}")
    print(f"TEST (Internal 5%) RMSD (Kabsch): {test_int_r:.4f} Å, MAE: {test_int_e:.4f} kcal/mol, R²: {test_int_r2:.4f}")
    print(f"TEST (Internal) inference: avg {test_int_avg_ms:.2f} ms/sample, total {test_int_total_s:.2f} s for {len(test_int_rows)} samples")
    print(f"TEST (External OOD) RMSD (Kabsch): {ood_r:.4f} Å, MAE: {ood_e:.4f} kcal/mol, R²: {ood_r2:.4f}")
    print(f"TEST (OOD) inference: avg {ood_avg_ms:.2f} ms/sample, total {ood_total_s:.2f} s for {len(ood_rows)} samples")
    print(f"TEST (Combined Int+OOD) RMSD: {comb_r:.4f} Å, MAE: {comb_e:.4f} kcal/mol, R²: {comb_r2:.4f}")
    print(f"TEST (Combined) inference: avg {comb_avg_ms:.2f} ms/sample, total {comb_total_s:.2f} s for {len(test_int_rows)+len(ood_rows)} samples")
    if len(test_int_rows) == 0 and len(ood_rows) == 0:
        print("No test reactions evaluated (all skipped due to mismatches or missing files).")
    else:
        if len(test_int_rows) > 0:
            print("\nPer-reaction INTERNAL test metrics (Kabsch RMSD):")
            for r in test_int_rows:
                tms = r.get('inference_ms', float('nan'))
                print(f"RID {r['rid']:>12} | atoms {r['n_atoms']:>4} | RMSD {r['rmsd_A_kabsch']:.4f} Å | "
                      f"E_pred {r['E_pred_kcalmol']:.3f} | E_true {r['E_true_kcalmol']:.3f} | "
                      f"MAE {r['mae_kcalmol']:.3f} kcal/mol | infer {tms:.1f} ms")
        if len(ood_rows) > 0:
            print("\nPer-reaction OOD test metrics (Kabsch RMSD):")
            for r in ood_rows:
                tms = r.get('inference_ms', float('nan'))
                print(f"RID {r['rid']:>12} | atoms {r['n_atoms']:>4} | RMSD {r['rmsd_A_kabsch']:.4f} Å | "
                      f"E_pred {r['E_pred_kcalmol']:.3f} | E_true {r['E_true_kcalmol']:.3f} | "
                      f"MAE {r['mae_kcalmol']:.3f} kcal/mol | infer {tms:.1f} ms")
    if args.pretrained is None:
        print("Initialization: scratch")
    else:
        print(f"Initialization: pretrained from {args.pretrained}")
    print('Total runtime: %.2f s' % (time.time() - t_py_start))
