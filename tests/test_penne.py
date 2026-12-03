import pytest
import torch
from torch import allclose

param = pytest.mark.parametrize

from PENNe_pytorch import PENNe, EGNNTrunk
from PENNe_pytorch.PENNe import exists, pyg_radius_graph

torch.set_default_dtype(torch.float64)

def random_orthogonal(reflect = False, dim = 3):
    skew = torch.randn(dim, dim)
    rot = torch.linalg.matrix_exp(skew - skew.T)
    return -rot if reflect else rot

@param('reflect', (False, True))
@param('cutoffs', (5.0, (6.0, 6.0, 4.0)))
@param('external_trunk', (False, True))
@param('polarizable', (True, False))
def test_equivariance(reflect, cutoffs, external_trunk, polarizable):
    trunk = EGNNTrunk(cutoffs = cutoffs) if external_trunk else None
    model = PENNe(cutoffs = cutoffs, trunk = trunk, polarizable = polarizable)

    if external_trunk:
        assert model.trunk is trunk
    else:
        assert isinstance(model.trunk, EGNNTrunk)

    R = random_orthogonal(reflect = reflect)
    T = torch.randn(1, 1, 3)

    species = torch.randint(0, 100, (2, 10))
    species[:, ::2] = 1
    coords = torch.randn(2, 10, 3) * 2.
    resonant_charges = torch.randn(2, 10)

    energy1, forces1 = model(species, coords @ R + T, resonant_charges = resonant_charges, return_forces = True)
    energy2, forces2 = model(species, coords, resonant_charges = resonant_charges, return_forces = True)

    assert allclose(energy1, energy2, atol = 1e-6), 'energy is invariant'
    assert allclose(forces1, forces2 @ R, atol = 1e-6), 'forces are equivariant'

@pytest.mark.skipif(not exists(pyg_radius_graph), reason = 'pyg-lib or torch-cluster not installed')
def test_pyg_and_normal_pathway_invariance():
    species = torch.randint(0, 100, (2, 12))
    species[:, ::2] = 1
    coords = torch.randn(2, 12, 3) * 3.
    coords[0, 1] = coords[0, 0] + torch.tensor([6., 0., 0.])
    resonant_charges = torch.randn(2, 12)

    model_normal = PENNe(dim = 32, cutoffs = (6.0, 6.0, 4.0), use_pyg = False)
    model_pyg = PENNe(dim = 32, cutoffs = (6.0, 6.0, 4.0), use_pyg = True)
    model_pyg.load_state_dict(model_normal.state_dict())

    e_normal, f_normal = model_normal(species, coords, resonant_charges = resonant_charges, return_forces = True)
    (e_normal.sum() + f_normal.square().sum()).backward()

    e_pyg, f_pyg = model_pyg(species, coords, resonant_charges = resonant_charges, return_forces = True)
    (e_pyg.sum() + f_pyg.square().sum()).backward()

    assert allclose(e_normal, e_pyg, atol = 1e-10)
    assert allclose(f_normal, f_pyg, atol = 1e-10)

    for (name, p1), (_, p2) in zip(model_normal.named_parameters(), model_pyg.named_parameters()):
        if exists(p1.grad) or exists(p2.grad):
            assert allclose(p1.grad, p2.grad, atol = 1e-9), f'grad mismatch on {name}'
