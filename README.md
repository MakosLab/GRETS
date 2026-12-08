# GRETS (Generate Energies Transition States)
---
# Overview

GRETS is a graph-transformer model for joint prediction of transition state geometries and activation barriers from reactant and product structures. 

The repository contains

- Source code
- Training scripts
- Evaluation scripts
- Training dataset links
- External organometallic benchmark dataset (.json)
- Model checkpoints
- Documentation

---
# Repository Structure
See Readme.md in each folder for more information on contents.

GRETS
- Training
  - Organics
  - Organometallics
- Inference
    - Organics
    - Organometallics
- Data

---
# Predicting TS Geometry and Activation Barrier
Pretrained GRETS can be used to predict TS strucutre and activation barrier from product and reactant structures without any retraining.

Prediction scripts are provided separately for the organic and organometallic implementations. These can be found in:
```
Predict/Organics
Predict/Organometallics
```
Each directory contains example submission script for single reaction inference and for multiple reaction inference.

## Input
GRETS requires reactant and product .xyz files as input. Reactant and product strucutres have to maintain the same atom ordering as GRETS assumes atom correspondence between reactant and product.

## Running Predictions
To predict TS strucutre and activation barrier use predict.py. The script will call for the checkpoint and .npz file, reactant and product geometry need to be provided.

## Command Line for One Reaction
```
python predict.py \
  --reactant reactant.xyz \
  --product product.xyz \
```

## Command Line for Multiple Reactions
```
python predict.py \
  --batch-csv examples/reactions.csv \

```

 When predicting multiple reactions, information must be stored in .csv file. CSV file has to follow the format below:

| id | reactant | product | 
| --- | --- | --- | 
| rxn1 | r1.xyz | p1.xyz | 
| rxn2 | r2.xyz | p2.xyz | 

If the reactant and product are not in the same directory as `predict.py`, the locations must be specified in the .csv.

## Inference using slrum:

To run through slrum, download `predict.sh`, update directives to match cluster it will be run on. The provided submission script defaults to running with GPUs, but can be modified to run on CPUs, this will not change performance.

This provides the required paths and command-line arguments to `predict.py`, including the pretrained model checkpoint and corresponding .npz statistics file.

`predict.py` can also be called directly using command-line arguments within the corresponding script directory. See the README in the relevant script directory for the complete list of available arguments and example commands.

---

# Installation

Clone the repository:
```
git clone https://github.com/MakosLab/GRETS
cd GRETS
```

Create a dedicated Conda environment:
```
conda create -n grets python=3.9
conda activate grets
```
Install the required dependencies:
```
pip install -r requirements.txt
```
GRETS model is implemented using PyTorch and PyTorch Geometric. GPU use is recommended for training but is not required for inference.

---


# Training
Each directory contains the submission script used for training, example submission script for training from exisitng checkpoint, and documentation describing the available command-line arguments and training settings.
## Organics
For training from scratch or for training from an existing checkpoint, see:
```
Training/Organics/README.md
```

## Organometallics

For training from scratch or for training from an existing checkpoint, see:
```
Training/Organometallics/README.md
```

---
# Data

The repository includes links on how to access Transition1x and Hydroform-22-TS, along with JSON file for the organometallic external test set.

## External Organometallic Benchmark

The repository includes a .json of structures used for external benchmark of organometallic reactions.

Contents include

- Reaction IDs
- Metal identity
- Activation barriers
- Reactant energies
- Product energies
- Transition-state energies
- Cartesian coordinates

See

```
Data/README.md
```

for complete documentation on how the information is stored.

---
