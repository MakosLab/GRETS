# External Organometallic Test Set

The external test-set JSON file includes the reaction ID, transition-metal identity, activation barrier, reactant/product/transition-state energies in both Hartree and kcal/mol, and the corresponding geometries.

The JSON file is organized as a list of reactions. Each reaction entry contains:

1. **Reaction ID** (`name`)

2. **Transition metal** (`metal`)

3. **Activation barrier in kcal/mol** (`activation_barrier_kcal_mol`)

4. **Energies** (`energies`)
   - Reactant energy in Hartree (`reactant_hartree`)
   - Product energy in Hartree (`product_hartree`)
   - Transition-state energy in Hartree (`ts_hartree`)
   - Reactant energy in kcal/mol (`reactant_kcal_mol`)
   - Product energy in kcal/mol (`product_kcal_mol`)
   - Transition-state energy in kcal/mol (`ts_kcal_mol`)

5. **Geometries** (`geometries`)
   - **Reactant geometry** (`reactant`)
     - Number of atoms (`num_atoms`)
     - Atomic symbols in file order (`symbols`)
     - Cartesian coordinates in Å (`positions_angstrom`)

   - **Product geometry** (`product`)
     - Number of atoms (`num_atoms`)
     - Atomic symbols in file order (`symbols`)
     - Cartesian coordinates in Å (`positions_angstrom`)

   - **Transition-state geometry** (`transition_state`)
     - Number of atoms (`num_atoms`)
     - Atomic symbols in file order (`symbols`)
     - Cartesian coordinates in Å (`positions_angstrom`)

## Related Dataset

The Hydroform-22-TS dataset is available from the
[reaction repository](https://github.com/lcmd-epfl/b2r2-reaction-rep)
and through [Zenodo](https://doi.org/10.5281/zenodo.7274529).
