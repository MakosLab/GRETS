#!/bin/bash
#SBATCH -p gpu 
#SBATCH -q gpu
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --mem=40G
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=logs/Organometallics_rxns_full_%j.out

module load miniconda3
source /share/apps/modulefiles/conda_init.sh
conda activate pytorch_gpu

python Organometallic_rxns_full.py \
 --add_arguments
