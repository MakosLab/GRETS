# GRETS (Generate Energies Transition States)
---
## Overview

GRETS is a graph-transformer model for joint prediction of transition state geometries and activation barriers from reactant and product structures. Preprint is available on Arxiv: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15005185/v1

The repository contains

- Source code
- Training scripts
- Evaluation scripts
- Training dataset links
- External organometallic benchmark dataset (.json)
- Model checkpoints
- Documentation

---
## Repository Structure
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
## Requirements
python==3.12

torch==2.4.1

torch-geometric==2.6.1

numpy==1.26.4

pandas==2.3.3

ase==3.26.0

scikit-learn==1.6.1

matplotlib==3.8.4


---
## Predicting TS Geometry and Activation Barrier
Pretrained GRETS can be used to predict TS strucutre and activation barrier from product and reactant structures without any retraining.

Prediction scripts are provided separately for the organic and organometallic implementations. These can be found in:
```
Predict/Organics
Predict/Organometallics
```
Each directory contains example submission script for single reaction inference and for multiple reaction inference.

### Input
GRETS requires the following inputs:

- Reactant geometry (`.xyz`)
- Product geometry (`.xyz`)

Reactant and product strucutres have to maintain the same atom ordering as GRETS assumes atom correspondence between reactant and product.

### Running Predictions

The prediction scripts automatically load the corresponding pretrained model checkpoint and normalization statistics file from the script directory unless alternative paths are specified.

#### Organic Reactions

From the main repository directory:

```
cd Prediction/Organics
```

```
python predict_organics.py --reactant rxxxx.xyz --product pxxxx.xyz
```
If the reactant and product .xyz files are located in a different directory, their relative or absolute paths must be specified. Reactant and product .xyz file names do not have to start with r/p.

#### Organometallic Reactions

From the main repository directory:

```
cd Prediction/Organometallics
```

```
python predict_organometallics.py --reactant rxxxx.xyz --product pxxxx.xyz
```
If the reactant and product .xyz files are located in a different directory, their relative or absolute paths must be specified. Reactant and product .xyz file names do not have to start with r/p.

---

## Installation

Model checkpoints are stored using Git Large File Storage (Git LFS), Git LFS must be used in order to download the full checkpoint .pt files. If the full checkpoint file is not downloaded, any script utilizing the checkpoints will not be able to run. 

Clone the repository:
```
git lfs install
```
```
git clone https://github.com/MakosLab/GRETS
```
```
cd GRETS
```
```
git lfs pull
```

Create a dedicated Conda environment and install the required dependencies:
```
pip install -r requirements.txt
```
GRETS model is implemented using PyTorch and PyTorch Geometric. GPU use is recommended for training but is not required for inference.


---


## Training
Each directory contains the submission script used for training, example submission script for training from exisitng checkpoint, and documentation describing the available command-line arguments and training settings.
### Organics
For training from scratch or for training from an existing checkpoint, see:
```
Training/Organics/README.md
```

### Organometallics

For training from scratch or for training from an existing checkpoint, see:
```
Training/Organometallics/README.md
```

---
## Data

The repository includes links on how to access Transition1x and Hydroform-22-TS, along with JSON file for the organometallic external test set.

### External Organometallic Benchmark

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
## Cite as
```
@article{Herndon2026,
  title = {Graph-Transformer for Accurate Transition-State Geometries and Barriers in Large Chemical Reactions},
  url = {http://dx.doi.org/10.26434/chemrxiv.15005185/v1},
  DOI = {10.26434/chemrxiv.15005185/v1},
  publisher = {American Chemical Society (ACS)},
  author = {Herndon,  Haizley L. and Makoś,  Małgorzata Z.},
  year = {2026},
  month = June 
}
```
