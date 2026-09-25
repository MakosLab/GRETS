## Script layout

The original `Organic_rxns_full.py` script is split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and .xyz export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_organics.py`: main training pipeline with checkpoint file calling optional

## Submission Argument for Training
```
python train_organics.py \   
   --augment_reverse \
   --test_mode forward \
   --outdir Organics_training
```
GRETS default arguments are those used in the paper for training.

## Submission Arguments Used for Evluation with Checkpoint
```
python train_organics.py \   
   --checkpoint organics_best_model_after_eft.pt \
   --eval_only \
   --augment_reverse \
   --test_mode both \
   --outdir test_forward_reverse 
```
And for evaluation on reverse only
```
python train_organics.py
   --checkpoint organics_best_model_after_eft.pt \
   --eval_only \
   --augment_reverse \
   --test_mode reverse \
   --outdir test_reverse
```

## Important

Naming conventions and folder locations and contents written into script will need to be changed, unless using the same conventions. 

## Reaction Naming

Written to find .xyz files with the naming conventions of rXXXXX.xyz, pXXXXX.xyz, and tsXXXXX.xyz. 

Searches .csv for reaction_number, reactant_energy_kcal, product_energy_kcal, ts_energy_kcal, and activation_energy_kcal.

## .xyz File Locations

Code looks for main folder and searches for csv with energies and folder with xyz. Transition1x_Endpoints folder contained a csv named Transition1x_energies.csv and another folder (xyz) with all the reactions.

# All Possible Arguments
If argument is not specified, it will default to the specification in the script. Arguments that can be made with the defaults are as follows:

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--root` | `Transition1x_Endpoints` | Path to the Transition1x dataset directory. |
| `--batch` | `16` | Batch size used during training and evaluation. |
| `--epochs` | `400` | Maximum number of training epochs. |
| `--lr` | `1e-4` | Learning rate for the optimizer. |
| `--hidden` | `256` | Hidden feature dimension used throughout the model. |
| `--gen_layers` | `12` | Number of transformer/message-passing layers. |
| `--cutoff` | `10.0 Å` | Distance cutoff used when constructing the molecular graph. |
| `--rbf_dim` | `16` | Number of radial basis functions used to encode interatomic distances. |
| `--dropout` | `0.20` | Dropout probability applied during training. |
| `--outdir` | `Pred` | Directory where checkpoints, logs, and evaluation results are saved. Note: Number shown has no significance. |
| `--grad_clip` | `1.0` | Maximum gradient norm used for gradient clipping. |
| `--logsig_min` | `-2.0` | Minimum allowed value for the predicted log standard deviation used in uncertainty estimation. |
| `--logsig_max` | `0.7` | Maximum allowed value for the predicted log standard deviation used in uncertainty estimation. |
| `--sigma_reg` | `0.006` | Regularization weight that discourages overly large predicted uncertainties. |
| `--e_ft` / `--no-e_ft` | `True` | Enable or disable energy-head fine-tuning after the main training stage. |
| `--e_ft_epochs` | `30` | Number of epochs used for energy-head fine-tuning. |
| `--e_ft_lr` | `6e-4` | Learning rate used during energy-head fine-tuning. |
| `--early_stop_patience` | `40` | Number of epochs without validation improvement before early stopping. |
| `--augment_reverse` / `--augment_reverse` | `True` | Enable or disable reverse reaction augmentation during training. |
| `--test_mode` | `forward` | Test on forward reactions, reverse reactions, or both (`forward`, `reverse`, or `both`). |
| `--checkpoint` | `None` | Loads checkpoint file. |
| `--val_only` | `False` | If enabled, it will skip training and only evaluate the checkpoint supplied. |

The GPU type specified in the example Slurm script is only required for the University of Alabamas HPC environment. On systems that automatically allocate appropriate GPU resources, this specification can be omitted. UAHPC scheduler otherwise defaults to the lowest-tier GPU instead of selecting one based on the job's memory requirements.
