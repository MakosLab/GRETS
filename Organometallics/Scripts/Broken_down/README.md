## Package layout

Each package is split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and .xyz export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_transition1x.py`: main training pipeline
- `inference.py`: command-line prediction of TS geometries and activation barriers from reactant/product .xyz files
- `inference.sh`: submission script for inference. Need checkpoint, .npz, reactant.xyz, product.xyz, and reaction energy

The original monolithic scripts are included as `Organometallics_rxns_full.py` for comparison.
