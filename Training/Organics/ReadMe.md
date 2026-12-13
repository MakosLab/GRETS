## Submission Arguments for Training

```bash
python train_organics.py \
   --root Transition1x_Endpoints \
   --augment_reverse \
   --test_mode forward \
   --outdir Organics_training
```

The default GRETS model and training hyperparameters are those used in the paper. Forward and reverse reactions are included in training and validation, while the test set contains only forward reactions by default.

Forward and reverse examples of the same reaction are assigned to the same dataset partition to prevent data leakage.

## Submission Arguments for Evaluation with a Checkpoint

For evaluation on forward reactions only:

```bash
python train_organics.py \
   --root Transition1x_Endpoints \
   --checkpoint organics_best_model_after_eft.pt \
   --eval_only \
   --augment_reverse \
   --test_mode forward \
   --outdir test_forward
```

For evaluation on both forward and reverse reactions:

```bash
python train_organics.py \
   --root Transition1x_Endpoints \
   --checkpoint organics_best_model_after_eft.pt \
   --eval_only \
   --augment_reverse \
   --test_mode both \
   --outdir test_forward_reverse
```

For evaluation on reverse reactions only:

```bash
python train_organics.py \
   --root Transition1x_Endpoints \
   --checkpoint organics_best_model_after_eft.pt \
   --eval_only \
   --augment_reverse \
   --test_mode reverse \
   --outdir test_reverse
```

The `--eval_only` argument skips training and energy-head fine-tuning and evaluates the supplied checkpoint. The model architecture must match that of the supplied checkpoint.

## Important

Naming conventions, dataset locations, and folder contents specified within the script must be maintained or modified to match the user's dataset.

Reactant, product, and transition state structures must contain the same atoms in the same order and should be consistently oriented.

Reaction energy is not used as an input to GRETS. Reactant and product energies are used during dataset preparation to calculate reference activation barriers for reverse reactions when reverse augmentation is enabled.

## Reaction Naming

The script searches for XYZ files using the following naming conventions:

- `rXXXXX.xyz`: Reactant structure
- `pXXXXX.xyz`: Product structure
- `tsXXXXX.xyz`: Reference transition state structure

The reaction identifier (`XXXXX`) must correspond to the `reaction_number` column in the CSV file.

The energy CSV contains the following columns:

- `reaction_number`
- `reactant_energy_kcal`
- `product_energy_kcal`
- `ts_energy_kcal`
- `activation_energy_kcal`

All energies must be provided in kcal/mol. The transition state energy column may be retained in the CSV but is not directly required by the training script.


## XYZ File Locations

The script searches the specified dataset directory for a CSV file containing reaction energies and a subdirectory containing the corresponding XYZ structures.

The expected dataset organization is:

```text
Transition1x_Endpoints/
├── Transition1x_energies.csv
└── geometries/
    ├── rXXXXX.xyz
    ├── pXXXXX.xyz
    ├── tsXXXXX.xyz
    └── ...
```

The dataset directory can be specified using the `--root` argument.

## Output Files

The specified output directory contains the trained model checkpoints, training history, evaluation metrics, predicted transition state structures, and numerical data for generating figures.

| File | Description |
| :--- | :--- |
| `best_model.pt` | Model checkpoint selected during joint training. |
| `best_model_after_eft.pt` | Final checkpoint following energy-head fine-tuning. |
| `organics_best_model_after_eft.pt` | Final model checkpoint for distribution and inference. |
| `organics_data.npz` | Normalization statistics, evaluation metrics, and plotting data. |
| `plots_and_timing_data.npz` | Numerical data for figure generation and inference timing. |
| `training_history.csv` | Training and validation loss history. |
| `energy_finetune_history.csv` | Energy-head fine-tuning loss history. |
| `train_per_reaction_metrics.csv` | Individual training reaction metrics. |
| `validation_per_reaction_metrics.csv` | Individual validation reaction metrics. |
| `internal_test_per_reaction_metrics.csv` | Individual test reaction metrics. |
| `test_per_reaction_metrics.csv` | Individual test reaction metrics using the original filename convention. |
| `test_direction_summary.csv` | Evaluation metrics separated by reaction direction. |
| `split_manifest.csv` | Reaction identifiers and dataset assignments. |
| `model_config.json` | Model configuration and training settings. |
| `validation.json` | Validation performance metrics. |
| `test_metrics.json` | Summary of evaluation metrics. |
| `xyz/` | Predicted transition state structures. |

Training histories and intermediate checkpoints are generated during training and are not reconstructed from model weights during checkpoint-only evaluation.

## All Possible Arguments

If an argument is not specified, it defaults to the value defined within the script. The default model and training hyperparameters correspond to the final organic GRETS model.

### General and Model Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--root` | `/path/to/Transition1x_Endpoints` | Path to the Transition1x dataset directory. Specify the appropriate path for your system. |
| `--batch` | `16` | Batch size used during training and validation. |
| `--epochs` | `400` | Maximum number of joint training epochs. |
| `--lr` | `1e-4` | Initial optimizer learning rate setting. The OneCycleLR scheduler uses a maximum learning rate of `3e-4`. |
| `--hidden` | `256` | Hidden feature dimension used throughout the model. |
| `--gen_layers` | `12` | Number of generator transformer and EGNN blocks. |
| `--energy_layers` | `6` | Number of message-passing layers in the energy prediction head. |
| `--cutoff` | `10.0` | Distance cutoff in Å used when constructing the molecular graph. |
| `--rbf_dim` | `16` | Number of radial basis functions used by the generator to encode interatomic distances. |
| `--dropout` | `0.20` | Dropout probability used by the generator during training. |
| `--energy_dropout` | `0.30` | Dropout probability used in the energy prediction head. |
| `--msg_drop` | `0.10` | Message dropout probability used in the energy prediction head. |
| `--outdir` | `results/seed_42_manual` | Directory where model checkpoints and evaluation results are saved. |
| `--seed` | `42` | Random seed used for model initialization and training. |
| `--grad_clip` | `1.0` | Maximum gradient norm used for gradient clipping. |

### Loss Function and Training Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--energy_loss` | `laplace` | Laplace negative log-likelihood used for activation barrier prediction. |
| `--geom_weight` | `1.25` | Weight assigned to the geometry loss. |
| `--dist_weight` | `0.05` | Weight assigned to the interatomic distance loss. |
| `--reactive_atom_weight` | `3.0` | Relative weighting of atoms involved in bond formation or cleavage in the geometry loss. |
| `--max_energy_weight` | `0.35` | Maximum weight assigned to the energy prediction loss during joint training. |
| `--energy_warmup` | `30` | Number of initial epochs before unfreezing the energy prediction head. |
| `--energy_ramp` | `50` | Number of epochs over which the energy loss weight increases to its maximum value. |
| `--energy_wd` | `1e-5` | Weight decay applied to the energy prediction head during joint training. |
| `--logsig_min` | `-2.0` | Minimum allowed predicted log variance in normalized activation barrier units. |
| `--logsig_max` | `0.7` | Maximum allowed predicted log variance in normalized activation barrier units. |
| `--sigma_reg` | `0.006` | Regularization weight applied to the predicted uncertainty parameter. |
| `--early_stop_patience` | `40` | Number of epochs without validation improvement before early stopping, following the energy weight ramp. |
| `--e_ft` / `--no-e_ft` | `True` | Enable or disable energy-head fine-tuning following joint training. |
| `--e_ft_epochs` | `30` | Number of energy-head fine-tuning epochs. |
| `--e_ft_lr` | `6e-4` | Learning rate used during energy-head fine-tuning. |

### Dataset and Evaluation Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--augment_reverse` / `--no-augment_reverse` | `True` | Enable or disable reverse reaction augmentation. |
| `--test_mode` | `forward` | Evaluate forward reactions, reverse reactions, or both (`forward`, `reverse`, or `both`). |
| `--checkpoint` | `None` | Path to an existing model checkpoint for evaluation. |
| `--eval_only` / `--no-eval_only` | `False` | Skip training and evaluate the supplied checkpoint. |
| `--validation_only` | `False` | Perform validation-only evaluation without the full test evaluation. |
| `--history` | `None` | Path to an existing training history CSV for checkpoint-only evaluation. |
| `--check_reference_split` | `False` | Check that the test dataset contains the expected 1,007 forward reactions. This option should not be enabled for combined forward and reverse testing. |

### Optional Experimental Arguments

The following arguments are retained for experimental configurations and are not enabled in the final model.

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--endpoints` | `False` | Enable additional endpoint conditioning in the energy prediction head. |
| `--reactive_pool` | `False` | Enable additional reactive atom pooling. |
| `--mae_weight` | `0.0` | Weight assigned to an additional MAE term in the energy loss. |
| `--improved_ft` | `False` | Enable the alternative experimental energy fine-tuning procedure. |
| `--select_mae` | `False` | Enable MAE-based checkpoint selection. |
| `--student_df` | `4.0` | Degrees of freedom for the experimental Student's t loss. Not used by the final Laplace model. |

The final training script requires the Laplace energy loss. Alternative energy loss functions retained in the implementation are not enabled in the final training configuration.

## HPC Submission

The GPU type specified in the example SLURM submission script is specific to the University of Alabama HPC environment. Users should modify the partition, GPU type, memory allocation, CPU allocation, and environment activation commands according to their computational resources.

On HPC systems that automatically allocate appropriate GPU resources, an explicit GPU model may not be necessary.
