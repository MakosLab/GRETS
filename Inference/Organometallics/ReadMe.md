# Command Line Inference
## Command Line for One Reaction
```
python inference.py \
  --reactant reactant.xyz \
  --product product.xyz \
  --delta-e ## \
  --checkpoint organometallics_best_model.pt \
  --stats organometallics_data.npz
```

## Command Line for Multiple Reactions
```
python inference.py \
  --batch-csv examples/reactions.csv \
  --checkpoint organometallics_best_model.pt \
  --stats organometallics_data.npz
```
 When predicting multiple reactions, information must be stored in .csv file. CSV file has to follow the format below:

| id | reactant | product | delta_e |
| --- | --- | --- | --- |
| rxn1 | r1.xyz | p1.xyz | ## |
| rxn2 | r2.xyz | p2.xyz | ## |

If the reactant and product are not in the same directory as `inference.py`, the locations must be specified in the .csv.

# Script Layout

- `models.py`: EGNN message passing layers, generator, energy head, and full GRETS model
- `inference.py`: command-line prediction of TS geometries and activation barriers from reactant/product .xyz files
