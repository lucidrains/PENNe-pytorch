<img src="./fig1.png" width="450px"></img>

## PENNe-pytorch (wip)

Implementation of [PENNe](https://arxiv.org/abs/2612.04288v1), Enabling Quantum-Mechanical Accuracy at Biomolecular Scale

## Install

```bash
$ pip install PENNe-pytorch
```

## Usage

```python
import torch
from PENNe_pytorch import PENNe

model = PENNe(
    num_species = 100,
    dim = 64,
    cutoffs = (6.0, 6.0, 6.0, 4.0), # angstrom cutoffs per layer (or a single float with depth)
    num_vector_channels = 8,
    num_virtual_sites = 4,
    num_radial_basis = 16,
    mlp_hidden_dims = (256, 128),
    moe_atomic_nums = (1,),         # atomic numbers / groups for MoE experts (+ default heavy expert); None or () for non-MoE
    sigma_pol = 6.0,                # polarization switching distance in angstroms
    dispersion_softening = 6.0      # dispersion softening radius in angstroms
)

species = torch.randint(0, 100, (2, 10))
coords = torch.randn(2, 10, 3)

energy, forces = model(species, coords, return_forces = True) # (2,), (2, 10, 3)

energy, forces, intermediates = model(species, coords, return_forces = True, return_intermediates = True)
# intermediates.coords, intermediates.virtual_site_coords, intermediates.relaxed_virtual_site_coords, intermediates.energies, ...
```

## Citations

```bibtex
@misc{dick2026penneenablingquantummechanicalaccuracy,
    title   = {PENNe: Enabling Quantum-Mechanical Accuracy at Biomolecular Scale}, 
    author  = {Sebastian Dick and Peter Skopp and Alexander G. Donchev and Michael Bergdorf and Abhijit Raman and Simon Axelrod and Milena Mathew and Mihail Bogojeski and Mark A. Moraes and David E. Shaw},
    year    = {2026},
    eprint  = {2612.04288},
    archivePrefix = {arXiv},
    primaryClass = {physics.chem-ph},
    url     = {https://arxiv.org/abs/2612.04288}, 
}
```
