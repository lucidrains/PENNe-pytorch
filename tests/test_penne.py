import pytest
import torch
from torch import allclose, tensor

param = pytest.mark.parametrize

from x_mlps_pytorch import MLP
from PENNe_pytorch import (
    PENNe,
    ExperimentalPENNe,
    PENNeIntermediates,
    EnergyBreakdown,
    EGNNTrunk,
    MoEMLP,
    AttentionResidual
)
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
@param('use_mask', (False, True))
@param('use_segment_ids', (False, True))
@param('moe_atomic_nums,expected_experts', (
    (None, 1),
    ((1,), 2),
    ((1, 6, 8), 4),
    ((1, (6, 7, 8), (15, 16)), 4)
))
@param('model_cls', (PENNe, ExperimentalPENNe), ids = ('standard', 'experimental'))
def test_equivariance(reflect, cutoffs, external_trunk, polarizable, use_mask, use_segment_ids, moe_atomic_nums, expected_experts, model_cls):
    model_kwargs = dict(cutoffs = cutoffs, moe_atomic_nums = moe_atomic_nums, use_segment_ids = use_segment_ids, **getattr(model_cls, 'keywords', {}))
    trunk = EGNNTrunk(**model_kwargs) if external_trunk else None
    model = model_cls(**model_kwargs, trunk = trunk, polarizable = polarizable)

    if external_trunk:
        assert model.trunk is trunk
    else:
        assert isinstance(model.trunk, EGNNTrunk)

    assert model.num_experts == expected_experts
    expected_mlp_cls = MLP if expected_experts == 1 else MoEMLP
    assert all(isinstance(layer.message_mlp, expected_mlp_cls) for layer in model.trunk.layers)
    assert all(exists(layer.same_segment_embed) == use_segment_ids for layer in model.trunk.layers)
    expected_attn_res = model_kwargs.get('use_attn_res', False)
    assert model.trunk.use_attn_res == expected_attn_res
    assert all((isinstance(m, AttentionResidual) if expected_attn_res else not exists(m)) for m in model.trunk.attn_res_layers)

    R = random_orthogonal(reflect = reflect)
    T = torch.randn(1, 1, 3)

    species = torch.randint(0, 100, (2, 10))
    species[:, :6] = tensor([1, 6, 7, 8, 15, 16])
    coords = torch.randn(2, 10, 3) * 2.
    resonant_charges = torch.randn(2, 10)

    mask = None
    if use_mask:
        mask = torch.ones(2, 10, dtype = torch.bool)
        mask[0, 7:] = False
        mask[1, 8:] = False

    segment_ids = None
    if use_segment_ids:
        segment_ids = torch.randint(0, 3, (2, 10))
        if use_mask:
            segment_ids[~mask] = -1

    energy1, forces1, inter1 = model(species, coords @ R + T, resonant_charges = resonant_charges, mask = mask, segment_ids = segment_ids, return_all = True)
    energy2, forces2, inter2 = model(species, coords, resonant_charges = resonant_charges, mask = mask, segment_ids = segment_ids, return_forces = True, return_intermediates = True)

    assert isinstance(inter2, PENNeIntermediates) and isinstance(inter2.energies, EnergyBreakdown)
    assert allclose(energy1, energy2, atol = 1e-6), 'energy is invariant'
    assert allclose(forces1, forces2 @ R, atol = 1e-6), 'forces are equivariant'
    assert allclose(sum(inter2.energies), energy2, atol = 1e-10), 'energy breakdown sums to total'
    assert allclose(inter1.coords, inter2.coords @ R + T, atol = 1e-6)
    assert allclose(inter1.virtual_site_coords, inter2.virtual_site_coords @ R + T, atol = 1e-6)
    assert allclose(inter1.relaxed_virtual_site_coords, inter2.relaxed_virtual_site_coords @ R + T, atol = 1e-6)
    assert allclose(inter1.drude_disp, inter2.drude_disp @ R, atol = 1e-6)
    assert allclose(inter1.scalar_feats, inter2.scalar_feats, atol = 1e-6)
    assert allclose(inter1.vector_feats, inter2.vector_feats @ R, atol = 1e-6)
    assert allclose(inter1.core_charges, inter2.core_charges, atol = 1e-6)
    assert allclose(inter1.virtual_site_charges, inter2.virtual_site_charges, atol = 1e-6)

    if not polarizable:
        assert allclose(inter2.drude_disp, torch.zeros_like(inter2.drude_disp), atol = 1e-12)

    if use_mask:
        assert allclose(forces2[~mask], torch.zeros_like(forces2[~mask]), atol = 1e-12), 'masked forces should be zero'
        unpad_segment_ids = segment_ids[:1, :7] if exists(segment_ids) else None
        e_unpad, f_unpad = model(species[:1, :7], coords[:1, :7], resonant_charges = resonant_charges[:1, :7], segment_ids = unpad_segment_ids, return_forces = True)
        assert allclose(energy2[:1], e_unpad, atol = 1e-6), 'masked energy matches unpadded'
        assert allclose(forces2[:1, :7], f_unpad, atol = 1e-6), 'masked forces match unpadded'

@pytest.mark.skipif(not exists(pyg_radius_graph), reason = 'pyg-lib or torch-cluster not installed')
@param('use_mask', (False, True))
@param('use_segment_ids', (False, True))
@param('moe_atomic_nums', (None, (1,), (1, 6, 8), (1, (6, 7, 8), (15, 16))))
def test_pyg_and_normal_pathway_invariance(use_mask, use_segment_ids, moe_atomic_nums):
    species = torch.randint(0, 100, (2, 12))
    species[:, :6] = tensor([1, 6, 7, 8, 15, 16])
    coords = torch.randn(2, 12, 3) * 3.
    coords[0, 1] = coords[0, 0] + tensor([6., 0., 0.])
    resonant_charges = torch.randn(2, 12)

    mask = None
    if use_mask:
        mask = torch.ones(2, 12, dtype = torch.bool)
        mask[0, 8:] = False
        mask[1, 10:] = False

    segment_ids = None
    if use_segment_ids:
        segment_ids = torch.randint(0, 3, (2, 12))
        segment_ids[0, 0] = 0
        segment_ids[0, 1] = 1

    model_normal = PENNe(dim = 32, cutoffs = (6.0, 6.0, 4.0), moe_atomic_nums = moe_atomic_nums, use_pyg = False, use_segment_ids = use_segment_ids)
    model_pyg = PENNe(dim = 32, cutoffs = (6.0, 6.0, 4.0), moe_atomic_nums = moe_atomic_nums, use_pyg = True, use_segment_ids = use_segment_ids)
    model_pyg.load_state_dict(model_normal.state_dict())

    e_normal, f_normal = model_normal(species, coords, resonant_charges = resonant_charges, mask = mask, segment_ids = segment_ids, return_forces = True)
    (e_normal.sum() + f_normal.square().sum()).backward()

    e_pyg, f_pyg = model_pyg(species, coords, resonant_charges = resonant_charges, mask = mask, segment_ids = segment_ids, return_forces = True)
    (e_pyg.sum() + f_pyg.square().sum()).backward()

    assert allclose(e_normal, e_pyg, atol = 1e-10)
    assert allclose(f_normal, f_pyg, atol = 1e-10)

    for (name, p1), (_, p2) in zip(model_normal.named_parameters(), model_pyg.named_parameters()):
        if exists(p1.grad) or exists(p2.grad):
            assert allclose(p1.grad, p2.grad, atol = 1e-9), f'grad mismatch on {name}'

@param('reflect', (False, True))
@param('use_mask', (False, True))
def test_attn_res_vectors(reflect, use_mask):
    model = ExperimentalPENNe(dim = 32, cutoffs = (6.0, 6.0, 4.0), num_vector_channels = 6, attn_res_vectors = True)

    assert model.trunk.use_attn_res and model.trunk.attn_res_vectors
    assert all(m.pseudo_query.shape == (7, 32) for m in model.trunk.attn_res_layers)

    for m in model.trunk.attn_res_layers:
        torch.nn.init.normal_(m.pseudo_query, std = 0.5)
        torch.nn.init.normal_(m.to_query[1].weight, std = 0.1)

    R, T = random_orthogonal(reflect = reflect), torch.randn(1, 1, 3)
    species = torch.randint(0, 100, (2, 10))
    coords = torch.randn(2, 10, 3) * 2.

    mask = None
    if use_mask:
        mask = torch.ones(2, 10, dtype = torch.bool)
        mask[0, 7:], mask[1, 8:] = False, False

    energy1, forces1, inter1 = model(species, coords @ R + T, mask = mask, return_all = True)
    energy2, forces2, inter2 = model(species, coords, mask = mask, return_all = True)

    assert allclose(energy1, energy2, atol = 1e-6)
    assert allclose(forces1, forces2 @ R, atol = 1e-6)
    assert allclose(inter1.vector_feats, inter2.vector_feats @ R, atol = 1e-6)
    assert allclose(inter1.virtual_site_coords, inter2.virtual_site_coords @ R + T, atol = 1e-6)

    if use_mask:
        e_unpad, f_unpad = model(species[:1, :7], coords[:1, :7], return_forces = True)
        assert allclose(energy2[:1], e_unpad, atol = 1e-6)
        assert allclose(forces2[:1, :7], f_unpad, atol = 1e-6)

    (energy2.sum() + forces2.square().sum()).backward()
    assert all(exists(m.pseudo_query.grad) and m.pseudo_query.grad.abs().max() > 0 for m in model.trunk.attn_res_layers)
