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
# Installation

To install:
```
git clone https://github.com/MakosLab/GRETS
```
Then:
```
cd GRETS
```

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

---

# Training
## Organics
To train GRETS for organic reactions see:



ReadMe.md provides an example submission script and information about arguments that can be made in the submission script are provided. Arguments that are not specified default to what is specified in the script.

## Organometallics


ReadMe.md provides an example submission script and information about arguments that can be made in the submission script are provided. Arguments that are not specified default to what is specified in the script.

---
# Inference

Pretrained GRETS can be used to predict TS strucutre and activation barrier from product and reactant structures without any retraining.

Inference scripts are provided separately for the organic and organometallic implementations. These can be found in:


## Input
GRETS requires reactant and product .xyz files as input. Reactant and product strucutres have to maintain the same atom ordering. GRETS assumes atom correspondence between reactant and product.

## Running Inference

Inference can be run using:

`inference.sh`

This provides the required paths and command-line arguments to `inference.py`, including the pretrained model checkpoint and corresponding .npz statistics file.

`inference.py` can also be called directly using command-line arguments within the corresponding script directory. For example:

```
python inference.py \
    --checkpoint /path/to/checkpoint.pt \
    --stats_npz /path/to/statistics.npz \
    --additional arguments here
```

See the README in the relevant script directory for the complete list of available arguments and example commands.


---

# Installation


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
