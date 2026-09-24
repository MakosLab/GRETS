python inference.py \
  --reactant reactant.xyz \ #location and name of reactant .xyz
  --product product.xyz \ #location and name of product .xyz
  --delta-e -8.2 \ #reaction energy
  --checkpoint best_model.pt \ 
  --stats plots_and_timing_data.npz
