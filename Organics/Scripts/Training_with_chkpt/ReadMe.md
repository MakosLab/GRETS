## Script layout

The original `Organic_rxns_full_with_chkpt.py` script is split into:

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and .xyz export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- `train_transition1x_with_chkpt.py`: main training pipeline with checkpoint file calling optional