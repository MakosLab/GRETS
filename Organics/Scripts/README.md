# Important

Naming conventions and folder locations and contents written into script will need to be changed, unless using the same conventions. 

## Reaction Naming

Written to find .xyz files with the naming conventions of rXXXXX.xyz, pXXXXX.xyz, and tsXXXXX.xyz. 

Searches .csv for reaction_number, reactant_energy_kcal, product_energy_kcal, ts_energy_kcal, and activation_energy_kcal.

## .xyz File Locations

Code looks for main folder and searches for csv with energies and folder with xyz. Transition1x_Endpoints folder contained a csv named Transition1x_energies.csv and another folder (xyz) with all the reactions.

# Submission Script
If argument is not specified, it will default to the specification in the script. Arguments that can be made with the defaults are as follows:

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--root` | `Transition1x_Endpoints` | Path to the Transition1x dataset directory. |
| `--batch` | `16` | Batch size used during training and evaluation. |
| `--epochs` | `400` | Maximum number of training epochs. |
| `--lr` | `1e-4` | Learning rate for the optimizer. |
| `--hidden` | `256` | Hidden feature dimension used throughout the model. |
| `--gen_layers` | `6` | Number of transformer/message-passing layers. |
| `--refine_steps` | `6` | Number of iterative coordinate refinement steps used to predict the transition-state geometry. |
| `--cutoff` | `10.0 Å` | Distance cutoff used when constructing the molecular graph. |
| `--rbf_dim` | `16` | Number of radial basis functions used to encode interatomic distances. |
| `--dropout` | `0.20` | Dropout probability applied during training. |
| `--aux_w_init` | `0.2` | Initial weight assigned to the auxiliary loss during training. |
| `--outdir` | `1036` | Directory where checkpoints, logs, and evaluation results are saved. Note: Number shown has no significance. |
| `--grad_clip` | `1.0` | Maximum gradient norm used for gradient clipping. |
| `--logsig_min` | `-2.0` | Minimum allowed value for the predicted log standard deviation used in uncertainty estimation. |
| `--logsig_max` | `0.7` | Maximum allowed value for the predicted log standard deviation used in uncertainty estimation. |
| `--sigma_reg` | `0.006` | Regularization weight that discourages overly large predicted uncertainties. |
| `--rank_w` | `0.25` | Weight applied to the pairwise ranking loss for activation barrier prediction. |
| `--rank_margin` | `0.25` | Margin used by the pairwise ranking loss. |
| `--rank_pairs` | `8192` | Maximum number of reaction pairs sampled per batch for the ranking loss. |
| `--use_saddle` / `--no-use_saddle` | `True` | Enable or disable the saddle-point loss during training. |
| `--saddle_stationary_w` | `0.06` | Weight applied to the stationary-point component of the saddle-point loss. |
| `--saddle_negcurv_w` | `0.005` | Weight applied to the negative-curvature component of the saddle-point loss. |
| `--saddle_after` | `30` | Epoch after which the saddle-point loss is enabled. |
| `--e_ft` / `--no-e_ft` | `True` | Enable or disable energy-head fine-tuning after the main training stage. |
| `--e_ft_epochs` | `30` | Number of epochs used for energy-head fine-tuning. |
| `--e_ft_lr` | `6e-4` | Learning rate used during energy-head fine-tuning. |
| `--early_stop_patience` | `40` | Number of epochs without validation improvement before early stopping. |
| `--augment_reverse` / `--no-augment_reverse` | `True` | Enable or disable reverse reaction augmentation during training. |
| `--test_mode` | `forward` | Test on forward reactions, reverse reactions, or both (`forward`, `reverse`, or `both`). |

The GPU type specified in the example Slurm script is only required for the University of Alabamas HPC environment. On systems that automatically allocate appropriate GPU resources, this specification can be omitted. UAHPC scheduler otherwise defaults to the lowest-tier GPU instead of selecting one based on the job's memory requirements.
