# GRETS Prediction

This directory contains the scripts and documentation required for GRETS TS structure and activation barrier prediction.

Separate prediction scripts are provided for **organic** and **organometallic** reactions because the models use different configurations and weights.

## Training Requirements

Before making a prediction:

1. Install the required dependencies as described in the main repository `README.md`.
2. Prepare data as described below.
3. Select either the organic or organometallic prediction.
4. Follow the instructions in the corresponding training README.

## Reaction Prediction
Required Inputs

- Reactant and Product .xyz file with correct atom correspndance (user provided)

If the reactant and product are not in the same directory as the prediction script, the locations must be specified in the submisssion line.

