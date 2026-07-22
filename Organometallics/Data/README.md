External test set .json includes the reaction ID, metal identity, activation barrier, all energies in both hatree and kcal/mol, and the geometries. 
The .json file is organized as a list of reactions. Each reaction entry contains
  1) Reaction ID (name) \
    
  2) Transition metal (metal)\
    
  3) Activation barrier in kcal/mol (activation_barrier_kcal_mol)\
    
  4) Energies (energies): Reactant, product, and transition state energies in Hatree and kcal/mol\
       a) (reactant_hartree, product_hatree, ts_hartree, reactant_kcal_mol, product_kcal_mol, ys_kcal_mol)\
   
  5) Geometries (geometries)\
      a) Reactant geometry (reactant)\
         1) Number of atoms (num_atoms)\
         2) Atoms in order (symbols)\
         3) XYZ coordinates (positions_angstrom)\
       b) Product geometry (product)\
         1) Number of atoms (num_atoms)\
         2) Atoms in order (symbols)\
         3) XYZ coordinates (positions_angstrom)\
       c) TS geometry (transition_state)\
         1) Number of atoms (num_atoms)\
         2) Atoms in order (symbols)\
         3) XYZ coordinates (positions_angstrom)  \
  
Hydroform-22-TS can be found at https://github.com/lcmd-epfl/b2r2-reaction-rep, withhttps://doi.org/10.5281/zenodo.7274529
