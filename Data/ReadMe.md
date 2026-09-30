#Organic Data

Transition1x data can be found at GitLab, https://gitlab.com/matschreiner/Transition1x, with https://doi.org/10.6084/m9.figshare.19614657.v4. Triplets (R, TS, P) have to be extracted.

#Organometallic Data

Hydroform-22-TS data can be found at GitHub, https://github.com/lcmd-epfl/b2r2-reaction-rep/tree/master/data/Hydroform-22-TS, with https://zenodo.org/records/7274529.

## External Organometallic Test Set

`Organometallics_external_test.json` contains the external organometallic reaction test set used to evaluate GRETS.

The dataset contains reactant, product, and transition-state geometries together with electronic energies, activation barriers, and metal identities for each reaction.

This dataset is intended for **external evaluation only** and was not used for training the GRETS organometallic model.

### File Format

The dataset is stored as a JSON list, where each element corresponds to one reaction.

Each reaction has the following structure:

```
{
  "name": "CoCat...",
  "metal": "Co",
  "activation_barrier_kcal_mol": 0.0,
  "energies": {
    "reactant_hartree": 0.0,
    "product_hartree": 0.0,
    "ts_hartree": 0.0,
    "reactant_kcal_mol": 0.0,
    "product_kcal_mol": 0.0,
    "ts_kcal_mol": 0.0
  },
  "geometries": {
    "reactant": {
      "num_atoms": 0,
      "symbols": [],
      "positions_angstrom": []
    },
    "product": {
      "num_atoms": 0,
      "symbols": [],
      "positions_angstrom": []
    },
    "transition_state": {
      "num_atoms": 0,
      "symbols": [],
      "positions_angstrom": []
    }
  }
}
```

The numerical values above are placeholders illustrating the organization of each entry.

### Reaction Metadata

- `name`

Unique reaction identifier inherited from the original dataset.

Example:

```
CoCat...
```

- `metal`

Element symbol of the transition metal associated with the reaction.

The metal identity is extracted from the beginning of the reaction name. For example:

```
CoCat... → Co
RhCat... → Rh
```

- `activation_barrier_kcal_mol`

Forward activation barrier for the reaction in kcal/mol. The value corresponds to the transition-state energy relative to the reactant.

### Energies

Electronic energies are stored under the `energies` field:

| Field | Description | Unit |
|---|---|---|
| `reactant_hartree` | Reactant electronic energy | Hartree |
| `product_hartree` | Product electronic energy | Hartree |
| `ts_hartree` | Transition-state electronic energy | Hartree |
| `reactant_kcal_mol` | Reactant energy | kcal mol⁻¹ |
| `product_kcal_mol` | Product energy | kcal mol⁻¹ |
| `ts_kcal_mol` | Transition-state energy | kcal mol⁻¹ |

### Geometries

Three molecular geometries are provided for every reaction:

```
geometries
├── reactant
├── product
└── transition_state
```

Each geometry contains:

- `num_atoms`

Number of atoms in the structure.

- `symbols`

Ordered list of atomic symbols.

For example:

```
"symbols": ["C", "O", "Rh", "H", "H"]
```

- `positions_angstrom`

Cartesian coordinates corresponding to the atoms listed in `symbols`.

Coordinates are reported in **angstroms (Å)** and have the form:

```
"positions_angstrom": [
  [x1, y1, z1],
  [x2, y2, z2],
  [x3, y3, z3]
]
```

The `i`th coordinate corresponds to the `i`th element in `symbols`.

For example:

```
{
  "symbols": ["C", "O"],
  "positions_angstrom": [
    [0.0000, 0.0000, 0.0000],
    [1.2000, 0.0000, 0.0000]
  ]
}
```

### Loading the Dataset

The dataset can be loaded directly in Python using the standard `json` library:

```
import json

with open("Organometallics_external_test.json", "r") as f:
    data = json.load(f)

print(f"Number of reactions: {len(data)}")
```

A single reaction can be accessed using:

```
reaction = data[0]

print(reaction["name"])
print(reaction["metal"])
print(reaction["activation_barrier_kcal_mol"])
```

The reactant geometry can be accessed using:

```
reactant = reaction["geometries"]["reactant"]

symbols = reactant["symbols"]
coordinates = reactant["positions_angstrom"]
```

Similarly, the transition-state coordinates can be obtained using:

```
ts_coordinates = reaction["geometries"]["transition_state"]["positions_angstrom"]
```

### Notes

- Cartesian coordinates are reported in Å.
- Electronic energies are provided in both Hartree and kcal mol⁻¹.
- Activation barriers are reported in kcal mol⁻¹.
- Reactant, product, and transition-state structures use consistent atom ordering.
- Each reaction is included only when reactant, product, and transition-state XYZ files are available.
- The dataset is intended as an external test set and should remain separate from model training and validation data.

