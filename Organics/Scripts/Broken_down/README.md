## Package layout

Each package is split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing/refinement layers, generator, refiner, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and XYZ export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_transition1x.py`: main training pipeline

The original monolithic scripts are included as `Organic_rxns_full.py` for comparison.
