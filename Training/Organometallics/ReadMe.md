## Script Layout

The full script `Organometallic_rxns_full.py` split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and .xyz export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_organometallics.py`: main training pipeline with optional checkpoint calling

## Submission Argument for Training
```
python train_organometallics.py \   
   --outdir Organometallics_training
```
GRETS default arguments are those used in the paper for training.

## Submission Arguments Used When Calling Checkpoint for Pretraining
```
python train_organometallics.py \   
   --checkpoint best_model_after_eft.pt \
   --outdir pretained 
```

## Important

Naming conventions and folder locations and contents written into script will need to be changed, unless using the same conventions. 

## Reaction Naming

Me = Metal

Written to find .xyz files with the naming conventions of MeCatXXX_reactant.xyz, MeCatXXX_product.xyz, and MeCatXXX_ts.xyz. 

Searches .csv for name, f_barr, en_react_kcalmol, en_prod_kcalmol, en_ts_kcalmol

## .xyz File Locations

Code looks for main folder and searches for train and test csv with energies and train and test folder with xyz. Hydroform_data folder contained both Hydroform_test_energies.csv and Hydroform_energies_kcal.csv (training and validation data) along with Hydroform_test_xyz and Hydroform_xyz folders.

# All Arguments that can be Changed

If argument is not specified, it will default to the specification in the script. Arguments that can be made with the defaults are as follows:

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--root` | `Hydroform_data` | Path to the training dataset directory. |
| `--csv` | `Hydroform_energies_kcal.csv` | CSV file containing training labels and metadata. |
| `--geom_dir` | `Hydroform_xyz` | Directory containing the training XYZ geometry files. |
| `--test_root` | `Hydroform_data` | Path to the external test dataset directory. |
| `--test_csv` | `Hydroform_test_energies.csv` | CSV file containing external test labels and metadata. |
| `--test_geom_dir` | `Hydroform_test_xyz` | Directory containing the external test XYZ geometry files. |
| `--batch` | `12` | Batch size used during training and evaluation. |
| `--epochs` | `500` | Maximum number of training epochs. |
| `--lr` | `1e-4` | Learning rate for the optimizer. |
| `--hidden` | `384` | Hidden feature dimension used throughout the model. |
| `--gen_layers` | `12` | Number of transformer/message-passing layers. |
| `--cutoff` | `14.0 Å` | Distance cutoff for constructing the molecular graph. |
| `--rbf_dim` | `32` | Number of radial basis functions used to encode interatomic distances. |
| `--dropout` | `0.10` | Dropout probability applied during training. |
| `--outdir` | `Pred` | Directory where checkpoints, logs, and evaluation results are saved. |
| `--xyz_dir` | `Pred_xyz` | Directory where predicted XYZ structures are written. |
| `--grad_clip` | `1.0` | Maximum gradient norm used for gradient clipping. |
| `--max_nbrs` | `24` | Maximum number of neighboring atoms retained for each atom in the molecular graph. |
| `--bond_scale` | `1.05` | Scaling factor applied to covalent radii when determining graph connectivity. |
| `--bond_extra` | `0.30 Å` | Additional tolerance added to bond detection to account for elongated transition-state bonds. |
| `--checkpoint` | None | Calls specified checkpoint file. |

The GPU type specified in the example Slurm script is only required for the University of Alabamas HPC environment. On systems that automatically allocate appropriate GPU resources, this specification can be omitted. UAHPC scheduler otherwise defaults to the lowest-tier GPU instead of selecting one based on the job's memory requirements.
