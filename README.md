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
# Training
## Organics


## Organometallics

---

# Features

- Graph Transformer architecture
- Transition state geometry prediction
- Activation barrier prediction
- Kabsch RMSD evaluation
- External benchmark dataset (Organometallics only)

---

# Repository Structure
See Readme.md in each folder for more information on contents.

GRETS
- Organics
  - Data
  - Model Checkpoints
  - Scripts
      - Broken Down
- Organometallics
    - Data
    - Model Checkpoints
    - Scripts
        - Broken Down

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
