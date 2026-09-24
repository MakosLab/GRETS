python inference.py \
  --reactant reactant.xyz \ #location and name of reactant .xyz file
  --product product.xyz \ #location and name of product .xyz file
  --delta-e -12.46 \ #reaction energy
  --batch-csv examples/reactions.csv \ #if predicting MULTIPLE
  --checkpoint best_model_after_eft.pt \ #checkpoint file
  --stats plots_and_timing_data.npzTSs #.npz file, contains stats and layers
