# Important

Naming conventions and folder locations and contents written into script will need to be changed, unless using the same conventions. 

## Reaction Naming

Me = Metal

Written to find .xyz files with the naming conventions of MeCatXXX_reactant.xyz, MeCatXXX_product.xyz, and MeCatXXX_ts.xyz. 

Searches .csv for name, f_barr, en_react_kcalmol, en_prod_kcalmol, en_ts_kcalmol

## .xyz File Locations

Code looks for main folder and searches for train and test csv with energies and train and test folder with xyz. Hydroform_data folder contained both Hydroform_test_energies.csv and Hydroform_energies_kcal.csv (training and validation data) along with Hydroform_test_xyz and Hydroform_xyz folders.

# Submission Script

The GPU type specified in the example Slurm script is only required for the University of Alabamas HPC environment. On systems that automatically allocate appropriate GPU resources, this specification can be omitted. UAHPC scheduler otherwise defaults to the lowest-tier GPU instead of selecting one based on the job's memory requirements.
