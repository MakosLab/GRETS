## Script layout

The original script is split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing/refinement layers, generator, refiner, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and XYZ export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_transition1x.py`: main training pipeline
- `train_transition1x_with_chkpt.py`: main training pipeline with checkpoint calling
- `inference.py`: command-line prediction of TS geometries and activation barriers from reactant/product .xyz files
- `inference.sh`: submission script for inference. Need checkpoint, .npz, reactant.xyz, product.xyz, and reaction energy

The original full script are included as `Organic_rxns_full.py` and `Organic_rxns_full_with_chkpt.py` for comparison.
