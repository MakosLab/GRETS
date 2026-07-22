# GRETS (Generate Refine Energies Transition States)

# Overview

GRETS is a graph-transformer model for joint prediction of transition-state geometries and activation barriers from reactant and product structures. 

The repository contains

- Source code
- Training scripts
- Evaluation scripts
- Training dataset links
- External organometallic benchmark dataset
- Model checkpoints
- Documentation

---

# Features

- Graph Transformer architecture
- Transition-state geometry prediction
- Activation barrier prediction
- Kabsch RMSD evaluation
- External benchmark dataset (Organometallics only)

---

# Repository Structure
See Redme.md in each folder for more information on contents.

GRETS
- Organics
  - Data
  - Model Checkpoints
      - Forward and Reverse
      - Forward Only
      - Reverse Only
  - Scripts
      - Broken Down
- Organometallics
    - Data
    - Model Checkpoints
    - Scripts
        - Broken Down

---

# Installation

---

# Input Format

GRETS expects

- Reactant geometry
- Product geometry
- Consistent atomic ordering between reactant and product

Supported coordinate format

- XYZ

---

# Output

The model predicts

- Transition-state geometry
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

for complete documentation.

---

# Evaluation Metrics

Transition-state geometry

- Kabsch RMSD (Å)

Activation barrier

- Mean Absolute Error (kcal/mol)

---

# Example Usage



---
