# Script Layout

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `training.py`: loss functions, training, and validation routines
- `evaluate.py`: evaluation, timing, and .xyz export utilities
- `utils.py`: numerical, Kabsch, and timing helpers
- inference.py: command-line prediction of TS geometries and activation barriers from reactant/product .xyz files
- inference.sh: submission script for inference. Need checkpoint, .npz, reactant.xyz, product.xyz, and reaction energy. If using --batch .csv has to contain:
  ```
  id, reactant, product, delta_e
  structures/r1.xyz, structures/p1.xyz, -12.46
  structures/r2.xyz, structures/p2.xyz, 8.31
  ```
