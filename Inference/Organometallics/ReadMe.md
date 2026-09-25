# Command Line Inference
## Command Line for One Reaction
```
python inference.py \
  --reactant reactant.xyz \
  --product product.xyz \
  --delta-e ## \
  --checkpoint best_model_after_eft.pt \
  --stats plots_and_timing_data.npz
```

## Command Line for Multiple Reactions
```
python inference.py \
  --batch-csv examples/reactions.csv \
  --checkpoint best_model_after_eft.pt \
  --stats plots_and_timing_data.npz
```
 When predicting multiple reactions, information must be stored in .csv file. CSV file has to follow the format below:

| id | reactant | product | delta_e |
| --- | --- | --- | --- |
| rxn1 | r1.xyz | p1.xyz | ## |
| rxn2 | r2.xyz | p2.xyz | ## |

If the reactant and product are not in the same directory as `inference.py`, the locations must be specified in the .csv.

# Script Layout

- `dataset.py`: dataset loading and reaction graph construction
- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `utils.py`: numerical and Kabsch helpers
- `inference.py`: command-line prediction of TS geometries and activation barriers from reactant/product .xyz files
