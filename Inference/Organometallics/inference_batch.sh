#!/bin/bash
#SBATCH -p gpu
#SBATCH -q gpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --gres=gpu:v100:1
#SBATCH --output=logs/inference_%j.out

module load miniconda3
source /share/apps/modulefiles/conda_init.sh
conda activate grets

python inference.py \
  --batch-csv examples/reactions.csv \
  --product product.xyz \
  --delta-e ## \
  --checkpoint organometallics_best_model_after_eft.pt \
  --stats organometallics_data.npz
