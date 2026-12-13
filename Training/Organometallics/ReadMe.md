## Submission Arguments for Training

```bash
python train_organometallics.py \
   --root Hydroform_data \
   --test_root Hydroform_data \
   --outdir Organometallics_training
```

The default GRETS model and training hyperparameters are those used in the paper. Training, validation, internal testing, and external testing are performed automatically.

Reactions sharing the same reaction identifier are assigned to the same dataset partition to prevent data leakage.

## Submission Arguments for Evaluation with a Checkpoint

```bash
python train_organometallics.py \
   --root Hydroform_data \
   --test_root Hydroform_data \
   --pretrained organometallics_best_model.pt \
   --eval_only \
   --outdir Organometallics_test
```

The `--eval_only` argument skips training and evaluates the supplied checkpoint on the training, validation, internal test, and external test datasets.

## Submission Arguments for Training with Pretrained Weights

```bash
python train_organometallics.py \
   --root Hydroform_data \
   --test_root Hydroform_data \
   --pretrained organometallics_best_model.pt \
   --outdir Organometallics_pretrained
```

When `--pretrained` is specified without `--eval_only`, the supplied model weights are used to initialize the model before training. The model architecture must match that of the supplied checkpoint.

## Important

Naming conventions, dataset locations, and folder contents specified within the script must be maintained or modified to match the user's dataset.

Reactant, product, and transition state structures must contain the same atoms in the same order. Product and reference transition state structures are aligned to their corresponding reactant structures using Kabsch alignment during dataset preparation.

Reaction energy is not required as an input to GRETS. The initial transition state geometry is constructed using the unbiased midpoint between the aligned reactant and product structures.

## Reaction Naming

Me = Metal

The script searches for XYZ files using the following naming conventions:

- `MeCatXXX_reactant.xyz`: Reactant structure
- `MeCatXXX_product.xyz`: Product structure
- `MeCatXXX_ts.xyz`: Reference transition state structure

The reaction identifier (`MeCatXXX`) must correspond to the `name` column in the CSV file.

The energy CSV requires the following columns:

- `name`: Reaction identifier.
- `f_barr`: Reference forward activation barrier in kcal/mol.

The `en_react_kcalmol`, `en_prod_kcalmol`, and `en_ts_kcalmol` columns may be retained in the original dataset but are not required by the finalized GRETS model. Organometallics did not use reverse augmentation and therefore does not require reactant and product energy to create the reverse activation barrier.

## XYZ File Locations

The script searches the specified dataset directories for CSV files containing activation barriers and subdirectories containing the corresponding XYZ structures.

The expected dataset organization is:

```text
Hydroform_data/
├── Hydroform_energies_kcal.csv
├── Hydroform_xyz/
│   ├── MeCatXXX_reactant.xyz
│   ├── MeCatXXX_product.xyz
│   ├── MeCatXXX_ts.xyz
│   └── ...
├── Hydroform_test_energies.csv
└── Hydroform_test_xyz/
    ├── MeCatXXX_reactant.xyz
    ├── MeCatXXX_product.xyz
    ├── MeCatXXX_ts.xyz
    └── ...
```

The `Hydroform_energies_kcal.csv` file and corresponding `Hydroform_xyz` directory are used to construct the training, validation, and internal test datasets using a stratified 90/5/5 split.

The `Hydroform_test_energies.csv` file and corresponding `Hydroform_test_xyz` directory contain the external test dataset.

The training and external test datasets may be stored in separate locations using the `--root` and `--test_root` arguments.

## Output Files

The specified output directory contains the trained model checkpoint, training history, evaluation metrics, predicted transition state structures, and numerical data for generating figures.

| File | Description |
| :--- | :--- |
| `best_model.pt` | Model checkpoint selected during training. |
| `organometallics_best_model.pt` | Final model checkpoint for distribution and inference. |
| `organometallics_data.npz` | Normalization statistics, evaluation metrics, and plotting data. |
| `0812_plots_data.npz` | Numerical data for figure generation and inference timing. |
| `training_history.csv` | Training and validation loss history. |
| `train_per_reaction_metrics.csv` | Individual training reaction metrics. |
| `validation_per_reaction_metrics.csv` | Individual validation reaction metrics. |
| `internal_test_per_reaction_metrics.csv` | Individual internal test reaction metrics. |
| `ood_per_reaction_metrics.csv` | Individual external test reaction metrics. |
| `combined_test_per_reaction_metrics.csv` | Combined internal and external test reaction metrics. |
| `split_manifest.csv` | Reaction identifiers and internal dataset assignments. |
| `ood_split_manifest.csv` | External test reaction identifiers. |
| `model_config.json` | Model configuration and training settings. |
| `validation.json` | Validation performance metrics. |
| `test_metrics.json` | Summary of evaluation metrics. |
| `xyz/` | Predicted internal and external test transition state structures. |

Training histories are generated during training and are not reconstructed from model weights during checkpoint-only evaluation.

## All Possible Arguments

If an argument is not specified, it defaults to the value defined within the script. The default model and training hyperparameters correspond to the final organometallic GRETS model.

### General and Model Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--batch` | `12` | Batch size used during training and validation. |
| `--epochs` | `500` | Maximum number of training epochs. |
| `--lr` | `1e-4` | Initial optimizer learning rate setting. The OneCycleLR scheduler uses a maximum learning rate of `3e-4`. |
| `--hidden` | `256` | Hidden feature dimension used throughout the model. |
| `--gen_layers` | `14` | Number of generator transformer and EGNN blocks. |
| `--cutoff` | `14.0` | Distance cutoff in Å used when constructing the molecular graph. |
| `--rbf_dim` | `32` | Number of radial basis functions used to encode interatomic distances. |
| `--dropout` | `0.10` | Dropout probability used by the generator during training. |
| `--outdir` | `Hydroform_final_results` | Directory where model checkpoints and evaluation results are saved. |
| `--xyz_dir` | `None` | Directory where predicted XYZ structures are written. Defaults to the `xyz` subdirectory within `--outdir`. |
| `--seed` | `42` | Random seed used for model initialization and training. |
| `--grad_clip` | `1.0` | Maximum gradient norm used for gradient clipping. |
| `--max_nbrs` | `24` | Maximum number of neighboring atoms retained for each atom in the molecular graph. |
| `--bond_scale` | `1.05` | Scaling factor applied to covalent radii when determining bond connectivity. |
| `--bond_extra` | `0.30` | Additional distance tolerance in Å applied when determining bond connectivity. |

### Loss Function and Training Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--energy_weight` | `0.10` | Weight assigned to the activation barrier prediction loss following the initial 60 geometry-only training epochs. |

The geometry loss weight, interatomic distance loss weight, and reactive atom weight are fixed within the script at `0.75`, `0.05`, and `6.0`, respectively.

Laplace negative log-likelihood is used for activation barrier prediction. The energy prediction head uses a dropout probability of `0.30`.

### Dataset and Evaluation Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--root` | `/path/to/Hydroform_data` | Path to the main dataset directory used to construct the training, validation, and internal test datasets. |
| `--csv` | `Hydroform_energies_kcal.csv` | CSV file containing reference activation barriers and reaction identifiers. |
| `--geom_dir` | `Hydroform_xyz` | Subdirectory containing the corresponding XYZ geometry files. |
| `--test_root` | `/path/to/Hydroform_data` | Path to the external test dataset directory. |
| `--test_csv` | `Hydroform_test_energies.csv` | CSV file containing external test activation barriers and reaction identifiers. |
| `--test_geom_dir` | `Hydroform_test_xyz` | Subdirectory containing the external test XYZ geometry files. |
| `--pretrained` | `None` | Path to an existing model checkpoint for pretrained initialization or checkpoint-only evaluation. |
| `--eval_only` | `False` | Skip training and evaluate the checkpoint supplied using `--pretrained`. |
| `--history` | `None` | Path to an existing training history CSV for checkpoint-only evaluation. |
| `--check_reference_split` | `False` | Verify that dataset sizes and training normalization statistics match the Hydroform dataset configuration used for the selected model. |
