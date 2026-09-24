#!/bin/bash
#SBATCH -p gpu
#SBATCH -q gpu
#SBATCH -n 1
#SBATCH -c 24
#SBATCH --mem=16G
#SBATCH --gres=gpu:v100:1
#SBATCH --output=logs/organics_%j.out

module load miniconda3
source /share/apps/modulefiles/conda_init.sh
conda activate pytorch_gpu

python Organic_rxns_full_with_chkpt.py \
    --add_arguments_here
