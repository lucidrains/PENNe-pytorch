import pytest
import torch

param = pytest.mark.parametrize

from PENNe_pytorch import PENNe, EGNNTrunk

torch.set_default_dtype(torch.float64)

def random_orthogonal(reflect = False, dim = 3):
    skew = torch.randn(dim, dim)
    rot = torch.linalg.matrix_exp(skew - skew.T)
    return -rot if reflect else rot

@param('reflect', (False, True))
@param('cutoffs', (5.0, (6.0, 6.0, 4.0)))
@param('external_trunk', (False, True))
def test_equivariance(reflect, cutoffs, external_trunk):
    trunk = EGNNTrunk(cutoffs = cutoffs) if external_trunk else None
    model = PENNe(cutoffs = cutoffs, trunk = trunk)

    if external_trunk:
        assert model.trunk is trunk
    else:
        assert isinstance(model.trunk, EGNNTrunk)

    R = random_orthogonal(reflect = reflect)
    T = torch.randn(1, 1, 3)

    species = torch.randint(0, 100, (2, 10))
    coords = torch.randn(2, 10, 3) * 2.
    resonant_charges = torch.randn(2, 10)

    energy1, forces1 = model(species, coords @ R + T, resonant_charges = resonant_charges, return_forces = True)
    energy2, forces2 = model(species, coords, resonant_charges = resonant_charges, return_forces = True)

    assert torch.allclose(energy1, energy2, atol = 1e-6), 'energy is invariant'
    assert torch.allclose(forces1, forces2 @ R, atol = 1e-6), 'forces are equivariant'
