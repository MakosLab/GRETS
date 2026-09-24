# GRETS (Generate Energies Transition States)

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
- Organics
  - Data
  - Model Checkpoints
  - Scripts
- Organometallics
    - Data
    - Model Checkpoints
    - Scripts

---
# Training
## Organics
To train the model for organic reactions see 
```
Organics/Scripts/Training/README.md
```
or 
```
Organics/Scripts/Training_with_chkpt/README.md
```
For code. If training from scratch use the codes provided in Training, if loading previous checkpoint file use codes provided in Training_with_chkpt. Each folder provides and example submission script, information about arguments that can be made in the submission script are provided in the ReadMe.md, arguments if not specified default to what is specified in the script. The arguments used when training the model are provided in the ReadMe.md, form training the default arguments were used.

## Organometallics
To train the model for organic reactions see 
```
Organometallics/Scripts/Training/README.md
```
or 
```
Organometallics/Scripts/Training_with_chkpt/README.md
```
For code. If training from scratch use the codes provided in Training, if loading previous checkpoint file use codes provided in Training_with_chkpt. Each folder provides and example submission script, information about arguments that can be made in the submission script are provided in the ReadMe.md, arguments if not specified default to what is specified in the script. The arguments used when training the model are provided in the ReadMe.md, form training the default arguments were used.

---

# Features

- Graph Transformer architecture
- Transition state geometry prediction
- Activation barrier prediction
- Kabsch RMSD evaluation
- External benchmark dataset (Organometallics only)

---

# Inference

Inside each broken down script directory is an inference.py and inference.sh. The corresponding checkpoint and .npz file are provided in the model checkpoints directory. More information is provided in the broken down script directory.

---

---

# Installation

---

# Input Format

GRETS expects

- Reactant geometry
- Product geometry
- Consistent atomic ordering and number between reactant and product 

Supported coordinate format

- .xyz file

---

# Output

The model predicts

- Transition state geometry (.xyz file)
- Activation barrier (kcal/mol)

---

# External Organometallic Benchmark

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
Organometallics/Data/README.md
```

for complete documentation on how the information is stored.

---

# Evaluation Metrics

Transitionnstate geometry

- Kabsch RMSD (Å)

Activation barrier

- Mean Absolute Error (kcal/mol)

---

# Example Usage



---
