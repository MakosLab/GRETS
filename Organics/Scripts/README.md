# Important

Naming conventions and folder locations and contents written into script will need to be changed, unless using the same conventions. 

## Reaction Naming

Written to find .xyz files with the naming conventions of rXXXXX.xyz, pXXXXX.xyz, and tsXXXXX.xyz. 

Searches .csv for reaction_number, reactant_energy_kcal, product_energy_kcal, ts_energy_kcal, and activation_energy_kcal.

## .xyz File Locations

Code looks for main folder and searches for csv with energies and folder with xyz. Transition1x_Endpoints folder contained a csv named Transition1x_energies.csv and another folder (xyz) with all the reactions.

# Submission Script

The GPU type specified in the example Slurm script is only required for the University of Alabamas HPC environment. On systems that automatically allocate appropriate GPU resources, this specification can be omitted. UAHPC scheduler otherwise defaults to the lowest-tier GPU instead of selecting one based on the job's memory requirements.
