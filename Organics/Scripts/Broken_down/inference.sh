#!/bin/bash
#SBATCH -p gpu
#SBATCH -q gpu
#SBATCH -n 1
#SBATCH -c 24
#SBATCH --mem=16G
#SBATCH --gres=gpu:v100:1
#SBATCH --output=logs/inference_%j.out

module load miniconda3
source /share/apps/modulefiles/conda_init.sh
conda activate pytorch_gpu

python inference.py \
  --reactant reactant.xyz \ #location and name of reactant .xyz file
  --product product.xyz \ #location and name of product .xyz file
  --delta-e -12.46 \ #reaction energy
  --batch-csv examples/reactions.csv \ #if predicting MULTIPLE
  --checkpoint best_model_after_eft.pt \ #checkpoint file
  --stats plots_and_timing_data.npzTSs #.npz file, contains stats and layers
