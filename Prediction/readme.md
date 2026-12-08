# GRETS Prediction

This directory contains the scripts and documentation required for GRETS TS structure and activation barrier prediction.

Separate prediction scripts are provided for **organic** and **organometallic** reactions because the models use different configurations and weights.

## Training Requirements

Before making a prediction:

1. Install the required dependencies as described in the main repository `README.md`.
2. Prepare data as described below.
3. Select either the organic or organometallic prediction.
4. Follow the instructions in the corresponding training README.

## Single Reaction Prediction
Required Inputs

- Reactant and Product .xyz file with correct atom correspndance (user provided)

If the reactant and product are not in the same directory as `predict.py`, the locations must be specified in the submisssion line.

## Multiple Reaction Prediction
Required Inputs

1. Reactant and Product .xyz files with correct atom correspndance (user provided)
2. CSV file with reaction ids, reactant .xyz, and product .xyz

When predicting multiple reactions, information must be stored in .csv file. CSV file has to follow the format below:
| id | reactant | product | 
| --- | --- | --- | 
| rxn1 | r1.xyz | p1.xyz | 
| rxn2 | r2.xyz | p2.xyz |

If the reactant and product are not in the same directory as `predict.py`, the locations must be specified in the .csv.
