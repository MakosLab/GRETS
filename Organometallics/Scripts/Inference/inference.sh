#!/bin/bash
#SBATCH -p gpu 
#SBATCH -q gpu
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=logs/Inference_%j.out

module load miniconda3
source /share/apps/modulefiles/conda_init.sh
conda activate pytorch_gpu

python inference.py \
  --reactant reactant.xyz \ #location and name of reactant .xyz
  --product product.xyz \ #location and name of product .xyz
  --delta-e -8.2 \ #reaction energy
  --checkpoint best_model.pt \ 
  --stats plots_and_timing_data.npz
