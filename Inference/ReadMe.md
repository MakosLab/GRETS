# GRETS Inferencce

This directory contains the scripts and documentation required for GRETS inference.

Separate inference scripts are provided for **organic** and **organometallic** reactions because the models use different configurations.

## Training Requirements

Before making a prediction:

1. Install the required dependencies as described in the main repository `README.md`.
2. Prepare data as described below.
3. Select either the organic or organometallic inference.
4. Follow the instructions in the corresponding training README.

## Single Reaction Prediction
Required Inputs

1. Reactant and Product .xyz file with correct atom correspndance (user provided)
2. Reaction energy (user provided)
3. Model checkpoint (provided in corresponding directory)
4. Model .npz file (provided in corresponding directory)

## Multiple Reaction Prediction
Required Inputs

1. Reactant and Product .xyz files with correct atom correspndance (user provided)
2. CSV file with reaction ids, reactant .xyz, product .xyz and reaction energy (user provided, see below for format)
3. Model checkpoint (provided in corresponding directory)
4. Model .npz file (provided in corresponding directory)

When predicting multiple reactions, information must be stored in .csv file. CSV file has to follow the format below:
| id | reactant | product | delta_e |
| --- | --- | --- | --- |
| rxn1 | r1.xyz | p1.xyz | ## |
| rxn2 | r2.xyz | p2.xyz | ## |

If the reactant and product are not in the same directory as `inference.py`, the locations must be specified in the .csv.
