External test set .json includes the reaction ID, metal identity, activation barrier, all energies in both hatree and kcal/mol, and the geometries. The .json file is organized as a list of reactions. Each reaction entry contains
  1) Reaction ID (name) 
  2) Transition metal (metal)
  3) Activation barrier in kcal/mol (activation_barrier_kcal_mol)
  4) Energies (energies): Reactant, product, and transition state energies in Hatree and kcal/mol
       (reactant_hartree, product_hatree, ts_hartree, reactant_kcal_mol, product_kcal_mol, ys_kcal_mol)
  6) Geometries (geometries)
       Reactant geometry (reactant)
         Number of atoms (num_atoms)
         Atoms in order (symbols)
         XYZ coordinates (positions_angstrom)
       Product geometry (product)
         Number of atoms (num_atoms)
         Atoms in order (symbols)
         XYZ coordinates (positions_angstrom)
       TS geometry (transition_state)
         Number of atoms (num_atoms)
         Atoms in order (symbols)
         XYZ coordinates (positions_angstrom)  

Hydroform-22-TS can be found at https://github.com/lcmd-epfl/b2r2-reaction-rep, withhttps://doi.org/10.5281/zenodo.7274529
