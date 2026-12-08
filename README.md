<img src="./fig1.png" width="450px"></img>

## PENNe-pytorch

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

```bibtex
@inproceedings{gasteiger2020directional,
    title     = {Directional Message Passing for Molecular Graphs},
    author    = {Johannes Gasteiger and Janek Gro{\ss} and Stephan G{\"u}nnemann},
    booktitle = {International Conference on Learning Representations (ICLR)},
    year      = {2020},
    url       = {https://arxiv.org/abs/2003.03123}
}
```

```bibtex
@inproceedings{satorras2021n,
    title     = {E(n) Equivariant Graph Neural Networks},
    author    = {Victor Garcia Satorras and Emiel Hoogeboom and Max Welling},
    booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
    volume    = {139},
    pages     = {9323--9332},
    year      = {2021},
    url       = {https://arxiv.org/abs/2102.09844}
}
```

```bibtex
@misc{shazeer2020glu,
    title   = {GLU Variants Improve Transformer},
    author  = {Noam Shazeer},
    year    = {2020},
    eprint  = {2002.05202},
    archivePrefix = {arXiv},
    url     = {https://arxiv.org/abs/2002.05202}
}
```

```bibtex
@misc{kimiteam2026attentionresiduals,
    title   = {Attention Residuals},
    author  = {Kimi Team and Guangyu Chen and Yu Zhang and Jianlin Su and Weixin Xu and Siyuan Pan and Yaoyu Wang and Yucheng Wang and Guanduo Chen and Bohong Yin and Yutian Chen and Junjie Yan and Ming Wei and Y. Zhang and Fanqing Meng and Chao Hong and Xiaotong Xie and Shaowei Liu and Enzhe Lu and Yunpeng Tai and Yanru Chen and Xin Men and Haiqing Guo and Y. Charles and Haoyu Lu and Lin Sui and Jinguo Zhu and Zaida Zhou and Weiran He and Weixiao Huang and Xinran Xu and Yuzhi Wang and Guokun Lai and Yulun Du and Yuxin Wu and Zhilin Yang and Xinyu Zhou},
    year    = {2026},
    eprint  = {2603.15031},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2603.15031}
}
```
