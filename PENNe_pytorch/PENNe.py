from __future__ import annotations
from collections import deque
from functools import lru_cache, partial
from math import log, pi, sqrt
from typing import Callable, NamedTuple

import torch
from torch import arange, cat, stack, tensor, where, Tensor
from torch.autograd import grad
from torch.nn import Module, ModuleList, Sequential, Linear, Embedding, Parameter, GELU, RMSNorm, init
import torch.nn.functional as F

import torch_geometric

# einstein notation

# b - batch
# n, i, j - atoms (center, neighbor)
# e - sparse directed edges within cutoff (src j -> dst i)
# d - scalar feature dimension
# x - spatial coordinates (3)
# c - vector channels (c1, c2 for virtual-site pairs)
# k - virtual sites
# m - particles per atom (core + virtual sites) / u-series terms / anderson history
# a, p - flattened virtual sites / particles
# f - radial basis functions
# s - readout scalar terms

import einx
from einops import rearrange, repeat, reduce, einsum, pack, unpack

from torch_einops_utils import (
    device_dtype,
    maybe_return,
    pack_with_inverse,
    tree_map_detach
)
from torch_einops_utils.shape import shape, size

from x_mlps_pytorch import MLP

# constants

NUM_CORES = 1
HYDROGEN_ATOMIC_NUM = 1
COULOMB_CONST = 332.06

READOUT_SCALARS = (
    'short_range_energy',
    'mbd_energy',
    'core_charge',
    'c6',
    'polarizability'
)

COULOMB_DAMPING_COEFFS = (1.0, 11 / 16, 3 / 16, 1 / 48)
DISPERSION_SOFTENING_COEFFS = (3 / 8, 6 / 8, -1 / 8)
TANH_OVER_R_COEFFS = (1.0, -1 / 3, 2 / 15, -17 / 315)
C2_CUTOFF_COEFFS = (10., -15., 6.)

# C1/C2 u-series parameters (Predescu et al. 2020, Table 1, b ≈ 1.63)

USERIES_B = 1.62976708826776469
USERIES_R0 = 2.75200266680234223
USERIES_W0 = 1.00780697934380681
USERIES_NUM_TERMS = 20

LinearNoBias = partial(Linear, bias = False)

# namedtuples

class EnergyBreakdown(NamedTuple):
    short_range: Tensor
    coulomb: Tensor
    polarization: Tensor
    dispersion: Tensor
    mbd: Tensor

    def detach(self):
        return tree_map_detach(self)

class PENNeIntermediates(NamedTuple):
    coords: Tensor
    scalar_feats: Tensor
    vector_feats: Tensor
    virtual_site_disp: Tensor
    virtual_site_coords: Tensor
    drude_disp: Tensor
    relaxed_virtual_site_coords: Tensor
    core_charges: Tensor
    virtual_site_charges: Tensor
    virtual_site_widths: Tensor
    c6: Tensor
    polarizability: Tensor
    energies: EnergyBreakdown

    def detach(self):
        return tree_map_detach(self)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def cast_tuple(v, length = 1):
    return v if isinstance(v, tuple) else ((v,) * length)

def resolve_cutoffs(
    cutoffs: float | tuple[float, ...] | list[float] | None,
    depth: int | None = None,
    *,
    default_cutoffs: tuple[float, ...] = (6.0, 6.0, 6.0, 4.0),
    default_cutoff = 6.0
):
    if not exists(cutoffs):
        return cast_tuple(default_cutoff, depth) if exists(depth) else default_cutoffs

    if isinstance(cutoffs, (int, float)):
        return cast_tuple(float(cutoffs), default(depth, len(default_cutoffs)))

    cutoffs = tuple(float(c) for c in cutoffs)
    assert not exists(depth) or len(cutoffs) == depth, f'expected {depth} cutoffs, got {len(cutoffs)}'
    return cutoffs

def is_atomic_num(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0

def resolve_moe_atomic_nums(
    atomic_nums: int | tuple[int | tuple[int, ...], ...] | None
) -> tuple[tuple[int, ...], ...]:
    if not exists(atomic_nums):
        return ()

    if isinstance(atomic_nums, int):
        atomic_nums = (atomic_nums,)

    groups = tuple(
        (item,) if isinstance(item, int) else tuple(item)
        for item in atomic_nums
    )

    flat = [z for group in groups for z in group]
    assert all(len(g) > 0 for g in groups), 'moe expert group cannot be empty'
    assert all(is_atomic_num(z) for z in flat), 'atomic numbers must be non-negative ints'
    assert len(flat) == len(set(flat)), 'duplicate atomic numbers across moe experts'
    return groups

def eval_poly(x: Tensor, coeffs: tuple[float, ...]):
    acc = coeffs[-1]
    for coeff in reversed(coeffs[:-1]):
        acc = acc * x + coeff
    return acc

def sigmoid_range(t, low, high):
    return low + (high - low) * t.sigmoid()

def safe_norm(t):
    sq = reduce(t.square(), '... x -> ...', 'sum')
    is_zero = sq <= torch.finfo(t.dtype).eps ** 2
    safe_sq = where(is_zero, 1., sq)
    return where(is_zero, 0., safe_sq.sqrt())

def pairwise_disp_and_dist(pos_a, pos_b = None):
    pos_b = default(pos_b, pos_a)
    disp = einx.subtract('b i x, b j x -> b i j x', pos_a, pos_b)
    return disp, safe_norm(disp)

def off_diagonal_mask(num_atoms, device):
    return ~torch.eye(num_atoms, device = device, dtype = torch.bool)

def interatomic_mask(num_atoms, sites_a, sites_b = None, *, device):
    sites_b = default(sites_b, sites_a)
    return repeat(off_diagonal_mask(num_atoms, device), 'i j -> (i m1) (j m2)', m1 = sites_a, m2 = sites_b)

def flatten_particle_pos(core_pos, site_pos):
    packed, _ = pack([core_pos, site_pos], 'b n * x')
    return rearrange(packed, 'b n m x -> b (n m) x')

def flatten_particle_scalars(core_vals, site_vals, num_virtual_sites):
    site_vals = repeat(site_vals, 'b n -> b n k', k = num_virtual_sites)
    packed, _ = pack([core_vals, site_vals], 'b n *')
    return rearrange(packed, 'b n m -> b (n m)')

def cap_vector_norm(vectors, max_norm, *, taylor_thresh_sq = 1e-4):
    r_sq = reduce(vectors.square(), '... x -> ...', 'sum')
    is_small = r_sq < taylor_thresh_sq

    r = where(is_small, 1., r_sq).sqrt()
    scale = where(is_small, eval_poly(r_sq, TANH_OVER_R_COEFFS), r.tanh() / r)
    return max_norm * einx.multiply('..., ... x -> ... x', scale, vectors)

def cutoff_envelope(distances: Tensor, cutoff: float, *, exponent: float = 6):
    return F.relu(1. - distances / cutoff).pow(exponent)

def c2_cutoff_envelope(distances: Tensor, cutoff: float):
    x = (distances / cutoff).clamp(max = 1.)
    return F.relu(1. - x.pow(3) * eval_poly(x, C2_CUTOFF_COEFFS))

def additive_interaction(geom_proj: Tensor, node_proj: Tensor) -> Tensor:
    return F.gelu(geom_proj + node_proj)

def bilinear_interaction(geom_proj: Tensor, node_proj: Tensor) -> Tensor:
    return F.silu(geom_proj) * node_proj

# radius graph

has_pyg_radius = getattr(
    torch_geometric.typing,
    'WITH_RADIUS',
    getattr(torch_geometric.typing, 'WITH_TORCH_CLUSTER', False)
)
pyg_radius_graph = torch_geometric.nn.radius_graph if has_pyg_radius else None

@torch.no_grad()
def build_radius_graph(
    coords: Tensor,
    cutoff: float,
    *,
    mask: Tensor | None = None,
    use_pyg: bool | None = None
):
    batch, num_atoms = shape(coords, '[b n] x')
    device = coords.device

    if batch == 0 or num_atoms <= 1:
        return torch.empty((2, 0), dtype = torch.long, device = device)

    coords = coords.detach()
    should_use_pyg = default(use_pyg, exists(pyg_radius_graph) and not coords.is_mps)

    if should_use_pyg:
        assert exists(pyg_radius_graph), 'use_pyg=True requires pyg-lib>=0.6.0 or torch-cluster'
        coords_flat = rearrange(coords, 'b n x -> (b n) x').contiguous()
        batch_idx = repeat(arange(batch, device = device), 'b -> (b n)', n = num_atoms).contiguous()
        edge_index = pyg_radius_graph(
            coords_flat,
            r = float(cutoff),
            batch = batch_idx,
            loop = False,
            max_num_neighbors = num_atoms,
            flow = 'source_to_target'
        )
        if exists(mask):
            mask_flat = rearrange(mask, 'b n -> (b n)')
            src, dst = edge_index
            edge_index = edge_index[:, mask_flat[src] & mask_flat[dst]]
        return edge_index

    dist = torch.cdist(coords, coords, compute_mode = 'donot_use_mm_for_euclid_dist')
    pair_mask = (dist < cutoff) & off_diagonal_mask(num_atoms, device)
    if exists(mask):
        pair_mask = pair_mask & einx.logical_and('b i, b j -> b i j', mask, mask)

    batch_idx, dst_local, src_local = pair_mask.nonzero(as_tuple = True)

    offset = batch_idx * num_atoms
    return stack((src_local + offset, dst_local + offset), dim = 0)

# nonbonded physics terms

def electrostatic_energy(
    kernel,
    charges,
    pair_mask,
    *,
    coulomb_const = COULOMB_CONST
):
    masked_kernel = where(pair_mask, kernel, 0.)
    energy = einsum(charges, masked_kernel, charges, 'b i, b i j, b j -> b')
    return 0.5 * coulomb_const * energy

def coulomb_kernel(
    distances,
    widths,
    *,
    clamp_dist = 0.1,
    damping_coeffs: tuple[float, ...] = COULOMB_DAMPING_COEFFS
):
    clamped = distances.clamp(min = clamp_dist)

    is_diffuse = widths > 0
    both_diffuse = einx.logical_and('b i, b j -> b i j', is_diffuse, is_diffuse)
    any_diffuse = einx.logical_or('b i, b j -> b i j', is_diffuse, is_diffuse)

    width_sq_sum = einx.add('b i, b j -> b i j', widths.square(), widths.square())
    pair_width = where(any_diffuse, where(both_diffuse, 0.5 * width_sq_sum, width_sq_sum), 1.).sqrt()

    scaled = clamped / pair_width
    damping = where(any_diffuse, 1. - eval_poly(scaled, damping_coeffs) * (-scaled).exp(), 1.)
    return damping / clamped

def coulomb_energy(
    distances,
    charges,
    widths,
    pair_mask,
    *,
    coulomb_const = COULOMB_CONST,
    clamp_dist = 0.1
):
    kernel = coulomb_kernel(distances, widths, clamp_dist = clamp_dist)
    return electrostatic_energy(kernel, charges, pair_mask, coulomb_const = coulomb_const)

@lru_cache(maxsize = 16)
def useries_far_params(
    device,
    dtype,
    b = USERIES_B,
    r0 = USERIES_R0,
    w0 = USERIES_W0,
    num_terms = USERIES_NUM_TERMS
):
    pref = 2. * log(b) * r0 / sqrt(2. * pi)
    inv_b = b ** -arange(num_terms, dtype = torch.float64)
    weights = pref * cat((inv_b.new_tensor((w0,)), inv_b[1:]))
    rates = 0.5 * (r0 * inv_b).square()
    tail = pref * (b ** -num_terms) / (1. - 1. / b)
    return weights.to(device = device, dtype = dtype), rates.to(device = device, dtype = dtype), tail

def useries_far(
    x: Tensor,
    *,
    b = USERIES_B,
    r0 = USERIES_R0,
    w0 = USERIES_W0,
    num_terms = USERIES_NUM_TERMS,
    deriv = False
):
    weights, rates, tail = useries_far_params(x.device, x.dtype, b, r0, w0, num_terms)
    gaussians = einx.multiply('..., m -> ... m', -x, rates).exp()

    if deriv:
        return -einsum(gaussians, weights * rates, '... m, m -> ...')

    return einsum(gaussians, weights, '... m, m -> ...') + tail

def soft_coulomb(
    distances,
    *,
    sigma_pol = 6.0,
    num_terms = USERIES_NUM_TERMS,
    deriv = False
):
    is_near = distances < sigma_pol
    x = where(is_near, (distances / sigma_pol).square(), 1.)
    safe_dist = where(is_near, 1., distances)

    if deriv:
        near = -2. * useries_far(x, num_terms = num_terms, deriv = True) / (sigma_pol ** 3)
        far = safe_dist.pow(-3)
    else:
        near = useries_far(x, num_terms = num_terms) / sigma_pol
        far = safe_dist.reciprocal()

    return where(is_near, near, far)

def spring_energy(
    drude_disp,
    spring_const,
    *,
    spring_cap = 1.0,
    eps = 1e-12
):
    disp_sq = reduce(drude_disp.square(), 'b n k x -> b n k', 'sum')
    cap_sq = spring_cap ** 2
    ratio = (1. - disp_sq / cap_sq).clamp(min = eps)

    site_energy = einx.multiply('b n, b n k -> b n k', spring_const * cap_sq, 1. - ratio.sqrt())
    return reduce(site_energy, 'b n k -> b', 'sum')

def dispersion_energy(
    nuclear_dist,
    c6,
    *,
    mask: Tensor | None = None,
    softening_radius = 6.0,
    softening_coeffs: tuple[float, ...] = DISPERSION_SOFTENING_COEFFS
):
    num_atoms = size(nuclear_dist, 'b [i] j')
    valid_pairs = off_diagonal_mask(num_atoms, nuclear_dist.device)
    if exists(mask):
        valid_pairs = einx.logical_and('i j, b i, b j -> b i j', valid_pairs, mask, mask)

    is_soft = nuclear_dist < softening_radius
    u_sq = where(is_soft, (nuclear_dist / softening_radius).square(), 1.)
    eff_dist = where(is_soft, softening_radius * eval_poly(u_sq, softening_coeffs), nuclear_dist)

    c6_pair = 2. * einx.multiply('b i, b j -> b i j', c6, c6) / einx.add('b i, b j -> b i j', c6, c6)

    safe_dist = where(valid_pairs, eff_dist, 1.)
    inv_r6 = where(valid_pairs, safe_dist.pow(-6), 0.)

    return -0.5 * reduce(c6_pair * inv_r6, 'b i j -> b', 'sum')

def drude_fixed_point_step(
    drude_disp,
    coords,
    site_pos,
    all_charges,
    virtual_charges,
    spring_const,
    site_to_all_mask,
    *,
    coulomb_const = COULOMB_CONST,
    sigma_pol = 6.0,
    spring_cap = 1.0
):
    num_atoms, num_virtual_sites = shape(site_pos, 'b [n k] x')

    relaxed_sites = site_pos + drude_disp
    all_pos = flatten_particle_pos(coords, relaxed_sites)
    sites_flat = rearrange(relaxed_sites, 'b n k x -> b (n k) x')
    disp_vec, dist = pairwise_disp_and_dist(sites_flat, all_pos)

    force_factor = where(site_to_all_mask, soft_coulomb(dist, sigma_pol = sigma_pol, deriv = True), 0.)

    raw_field = einsum(force_factor, all_charges, disp_vec, 'b a p, b p, b a p x -> b a x')
    raw_field = rearrange(raw_field, 'b (n k) x -> b n k x', n = num_atoms, k = num_virtual_sites)

    field_to_disp = coulomb_const * virtual_charges / spring_const
    harmonic_disp = einx.multiply('b n, b n k x -> b n k x', field_to_disp, raw_field)
    harmonic_disp_sq = reduce(harmonic_disp.square(), 'b n k x -> b n k', 'sum')

    disp_scale = (1. + harmonic_disp_sq / (spring_cap ** 2)).rsqrt()
    return einx.multiply('b n k x, b n k -> b n k x', harmonic_disp, disp_scale)

def anderson_extrapolate(x, residual, dx_hist, df_hist, damping, reg):
    dx = stack(tuple(dx_hist), dim = -1)
    df = stack(tuple(df_hist), dim = -1)

    gram = einsum(df, df, 'b d m1, b d m2 -> b m1 m2')
    rhs = einsum(df, residual, 'b d m, b d -> b m')

    eye = torch.eye(len(df_hist), **device_dtype(gram))
    scale = gram.diagonal(dim1 = -2, dim2 = -1).mean(dim = -1).clamp(min = 1e-12)
    eff_reg = max(reg, 10.0 * torch.finfo(gram.dtype).eps)
    reg_gram = gram + einx.multiply('b, m1 m2 -> b m1 m2', eff_reg * scale, eye)

    weights = torch.linalg.solve(reg_gram, rhs)
    return x + damping * residual - einsum(dx + damping * df, weights, 'b d m, b m -> b d')

@torch.no_grad()
def relax_drude_sites(
    step_fn,
    site_pos,
    *,
    spring_cap = 1.0,
    max_iter = 50,
    tol = 1e-7,
    damping = 0.5,
    anderson_depth = 8,
    anderson_reg = 1e-10
):
    drude_disp = torch.zeros_like(site_pos)

    if site_pos.numel() == 0:
        return drude_disp

    num_atoms, num_virtual_sites = shape(site_pos, 'b [n k] x')
    eff_tol = max(tol, 10.0 * torch.finfo(site_pos.dtype).eps)
    safe_cap = 0.99 * spring_cap

    dx_hist = deque(maxlen = max(anderson_depth, 0))
    df_hist = deque(maxlen = max(anderson_depth, 0))
    prev_x = prev_f = None

    for _ in range(max_iter):
        target_disp = step_fn(drude_disp)
        residual = target_disp - drude_disp

        if safe_norm(residual).max() < eff_tol:
            return target_disp

        x = rearrange(drude_disp, 'b n k x -> b (n k x)')
        f = rearrange(residual, 'b n k x -> b (n k x)')

        if exists(prev_x) and anderson_depth > 0:
            dx_hist.append(x - prev_x)
            df_hist.append(f - prev_f)

        prev_x, prev_f = x, f
        damped = torch.lerp(drude_disp, target_disp, damping)

        if not df_hist:
            drude_disp = damped
            continue

        extrap = anderson_extrapolate(x, f, dx_hist, df_hist, damping, anderson_reg)
        candidate = rearrange(extrap, 'b (n k x) -> b n k x', n = num_atoms, k = num_virtual_sites)

        max_norm = reduce(safe_norm(candidate), 'b n k -> b', 'max')
        invalid = (max_norm >= safe_cap) | ~torch.isfinite(max_norm)
        drude_disp = einx.where('b, b n k x, b n k x -> b n k x', invalid, damped, candidate)

    return drude_disp

@maybe_return('drude_disp', primary = 'energy')
def polarization_energy(
    coords,
    site_pos,
    virtual_charges,
    polarizability,
    unrelaxed_dist,
    all_charges,
    diff_atom_mask,
    *,
    coulomb_const = COULOMB_CONST,
    sigma_pol = 6.0,
    spring_cap = 1.0,
    min_spring_const = 1e-8,
    max_iter = 50,
    tol = 1e-7,
    damping = 0.5,
    anderson_depth = 8,
    differentiable_adjoint = True
):
    num_atoms, num_virtual_sites = shape(site_pos, 'b [n k] x')
    num_particles_per_atom = size(all_charges, 'b [p]') // num_atoms
    site_to_all_mask = interatomic_mask(num_atoms, num_virtual_sites, num_particles_per_atom, device = site_pos.device)

    spring_const = (
        num_virtual_sites * virtual_charges.square() * coulomb_const / polarizability
    ).clamp(min = min_spring_const)

    step_fn = partial(
        drude_fixed_point_step,
        coords = coords,
        site_pos = site_pos,
        all_charges = all_charges,
        virtual_charges = virtual_charges,
        spring_const = spring_const,
        site_to_all_mask = site_to_all_mask,
        coulomb_const = coulomb_const,
        sigma_pol = sigma_pol,
        spring_cap = spring_cap
    )

    drude_disp = relax_drude_sites(
        step_fn,
        site_pos,
        spring_cap = spring_cap,
        max_iter = max_iter,
        tol = tol,
        damping = damping,
        anderson_depth = anderson_depth
    )

    # one differentiable fixed-point step attaches the local spring-Hessian adjoint (section S1.6.5)

    if differentiable_adjoint and torch.is_grad_enabled():
        drude_disp = step_fn(drude_disp)

    relaxed_pos = flatten_particle_pos(coords, site_pos + drude_disp)
    _, relaxed_dist = pairwise_disp_and_dist(relaxed_pos)

    delta_soft_kernel = (
        soft_coulomb(relaxed_dist, sigma_pol = sigma_pol)
        - soft_coulomb(unrelaxed_dist, sigma_pol = sigma_pol)
    )

    e_soft_delta = electrostatic_energy(delta_soft_kernel, all_charges, diff_atom_mask, coulomb_const = coulomb_const)
    e_spring = spring_energy(drude_disp, spring_const, spring_cap = spring_cap)

    return e_soft_delta + e_spring, drude_disp

# classes

class FourierRadialBasis(Module):
    def __init__(
        self,
        num_basis,
        *,
        cutoff,
        envelope_exponent = 6,
        envelope_fn: Callable | None = None
    ):
        super().__init__()
        self.cutoff = cutoff
        self.envelope = default(envelope_fn, partial(cutoff_envelope, exponent = envelope_exponent))

        freqs = torch.linspace(1., num_basis, num_basis) * (pi / cutoff)
        self.register_buffer('freqs', freqs, persistent = False)

    def forward(self, distances):
        envelope = self.envelope(distances, self.cutoff)
        angles = einx.multiply('..., f -> ... f', distances, self.freqs)
        return einx.multiply('... f, ... -> ... f', angles.sin(), envelope)

class MoEMLP(Module):
    def __init__(
        self,
        *dims,
        num_experts = 1,
        activation = None
    ):
        super().__init__()
        assert num_experts >= 1, 'num_experts must be at least 1'

        activation = default(activation, GELU())
        self.num_experts = num_experts
        self.experts = ModuleList([MLP(*dims, activation = activation) for _ in range(num_experts)])

    def forward(
        self,
        x: Tensor,
        expert_ids: Tensor | None = None
    ):
        if self.num_experts == 1 or not exists(expert_ids):
            return self.experts[0](x)

        assert x.shape[:-1] == expert_ids.shape
        x_flat, inverse_pack = pack_with_inverse(x, '* d')

        if x_flat.shape[0] == 0:
            return self.experts[0](x)

        expert_ids_flat = expert_ids.reshape(-1).long()
        counts = torch.bincount(expert_ids_flat, minlength = self.num_experts).tolist()
        assert len(counts) == self.num_experts, f'expert_ids must be in [0, {self.num_experts - 1}]'

        active = [i for i, count in enumerate(counts) if count > 0]

        if len(active) == 1:
            return self.experts[active[0]](x)

        order = expert_ids_flat.argsort(stable = True)
        chunks = x_flat[order].split(counts, dim = 0)
        out_sorted = cat([expert(chunk) for expert, chunk, count in zip(self.experts, chunks, counts) if count > 0], dim = 0)

        inv_order = torch.empty_like(order)
        inv_order[order] = arange(order.numel(), device = order.device)
        return inverse_pack(out_sorted[inv_order])

class AttentionResidual(Module):
    def __init__(
        self,
        dim,
        *,
        num_vectors = 0,
        eps = 1e-6
    ):
        super().__init__()
        assert num_vectors >= 0
        self.scale = dim ** -0.5
        self.num_vectors = num_vectors
        self.has_vectors = num_vectors > 0

        self.pseudo_query = Parameter(torch.zeros(1 + num_vectors, dim))
        self.k_norm = RMSNorm(dim, eps = eps)

        to_query = LinearNoBias(dim, dim)
        init.zeros_(to_query.weight)

        self.to_query = Sequential(
            RMSNorm(dim, eps = eps),
            to_query
        )

    def forward(
        self,
        hiddens: list[Tensor],
        vector_hiddens: list[Tensor] | None = None
    ):
        assert exists(vector_hiddens) == self.has_vectors

        stacked = stack(hiddens, dim = 0)
        keys = self.k_norm(stacked)

        query = einx.add('q d, n d -> n q d', self.pseudo_query, self.to_query(stacked.sum(dim = 0)))

        sim = einsum(query, keys, 'n q d, l n d -> l n q') * self.scale
        attn = sim.softmax(dim = 0)

        scalar_out = einsum(attn[..., 0], stacked, 'l n, l n d -> n d')

        if not self.has_vectors:
            return scalar_out

        assert len(vector_hiddens) == len(hiddens)

        stacked_vectors = stack(vector_hiddens, dim = 0)
        vector_out = einsum(attn[..., 1:], stacked_vectors, 'l n c, l n c x -> n c x')

        return scalar_out, vector_out

class EGNNLayer(Module):
    def __init__(
        self,
        *,
        dim,
        num_vector_channels,
        num_radial_basis,
        cutoff,
        mlp_hidden_dims: tuple[int, ...] = (256, 128),
        radial_envelope_exponent = 6,
        edge_taper_exponent = 2,
        message_scale = 1e-2,
        scalar_message_scale: float | None = None,
        charge_flow_scale: float | None = None,
        vector_message_scale: float | None = None,
        vector_coeff_bound = 0.5,
        num_experts = 1,
        cutoff_envelope_fn: Callable | tuple[Callable | None, Callable | None] | None = None,
        interaction_fn: Callable | None = None,
        use_segment_ids = False,
        prenorm = False
    ):
        super().__init__()
        assert num_experts >= 1, 'num_experts must be at least 1'
        assert len(mlp_hidden_dims) >= 1, 'mlp_hidden_dims must be non-empty'

        self.cutoff = cutoff
        self.scalar_message_scale = default(scalar_message_scale, message_scale)
        self.charge_flow_scale = default(charge_flow_scale, message_scale)
        self.vector_message_scale = default(vector_message_scale, message_scale)
        self.vector_coeff_bound = vector_coeff_bound
        self.num_experts = num_experts
        self.interaction_fn = default(interaction_fn, additive_interaction)

        radial_envelope_fn, edge_taper_fn = cast_tuple(cutoff_envelope_fn, 2)

        self.radial_basis = FourierRadialBasis(
            num_radial_basis,
            cutoff = cutoff,
            envelope_exponent = radial_envelope_exponent,
            envelope_fn = radial_envelope_fn
        )

        self.edge_taper = default(edge_taper_fn, partial(cutoff_envelope, exponent = edge_taper_exponent))

        dim_interaction, *mlp_rest_dims = mlp_hidden_dims
        dim_node = dim + NUM_CORES + num_vector_channels

        self.scalar_norm = RMSNorm(dim, eps = 1e-6) if prenorm else None

        self.to_nuclear_pair = LinearNoBias(num_radial_basis, dim_interaction)
        self.to_nuclear_virtual = LinearNoBias(num_vector_channels * num_radial_basis, dim_interaction)
        self.to_virtual_virtual = LinearNoBias(num_vector_channels * num_vector_channels, dim_interaction)
        self.to_center_node = LinearNoBias(dim_node, dim_interaction)
        self.to_neighbor_node = Linear(dim_node, dim_interaction)

        self.same_segment_embed = None
        if use_segment_ids:
            self.same_segment_embed = Embedding(2, dim_interaction)
            init.normal_(self.same_segment_embed.weight, std = 0.02)

        self.message_mlp = (
            MLP(dim_interaction, *mlp_rest_dims, dim_node, activation = GELU())
            if num_experts == 1 else
            MoEMLP(dim_interaction, *mlp_rest_dims, dim_node, num_experts = num_experts, activation = GELU())
        )

    def forward(
        self,
        scalar_feats: Tensor,
        vector_feats: Tensor,
        core_charges: Tensor,
        virtual_charges: Tensor,
        edge_index: Tensor,
        edge_disp: Tensor,
        edge_dist: Tensor,
        expert_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        add_scalar_residual = True
    ):
        assert exists(segment_ids) == exists(self.same_segment_embed), 'segment_ids must be passed if and only if use_segment_ids is True'

        if edge_index.numel() == 0:
            scalar_out = scalar_feats if add_scalar_residual else torch.zeros_like(scalar_feats)
            return scalar_out, vector_feats, virtual_charges

        num_total_atoms = size(scalar_feats, '[n] d')
        num_vector_channels = size(vector_feats, 'n [c] x')

        src, dst = edge_index

        # sparse pairwise virtual-site geometry (eq. S1)

        vec_i, vec_j = vector_feats[dst], vector_feats[src]

        nuclear_virtual_disp = einx.add('e x, e c x -> e c x', edge_disp, vec_i)
        nuclear_virtual_dist = safe_norm(nuclear_virtual_disp)

        virtual_virtual_disp = einx.subtract('e c1 x, e c2 x -> e c1 c2 x', nuclear_virtual_disp, vec_j)
        virtual_virtual_dist = safe_norm(virtual_virtual_disp)
        rel_virtual_virtual_dist = einx.subtract('e c1 c2, e -> e c1 c2', virtual_virtual_dist, edge_dist)

        # fourier radial basis (eq. S2)

        nuclear_basis = self.radial_basis(edge_dist)
        nuclear_virtual_basis = rearrange(self.radial_basis(nuclear_virtual_dist), 'e c f -> e (c f)')
        rel_virtual_virtual_dist = rearrange(rel_virtual_virtual_dist, 'e c1 c2 -> e (c1 c2)')

        # interaction space and species-routed MoE message mlp (eq. S4)

        normed_scalar = self.scalar_norm(scalar_feats) if exists(self.scalar_norm) else scalar_feats
        node_feats, node_packed_shape = pack([normed_scalar, core_charges, virtual_charges], 'n *')

        center_proj = self.to_center_node(node_feats)
        neighbor_proj = self.to_neighbor_node(node_feats)

        geom_proj = (
            self.to_nuclear_pair(nuclear_basis)
            + self.to_nuclear_virtual(nuclear_virtual_basis)
            + self.to_virtual_virtual(rel_virtual_virtual_dist)
        )

        if exists(self.same_segment_embed):
            assert segment_ids.shape == (num_total_atoms,)
            is_same_segment = (segment_ids[dst] == segment_ids[src]).long()
            geom_proj = geom_proj + self.same_segment_embed(is_same_segment)

        node_proj = center_proj[dst] + neighbor_proj[src]

        interaction = self.interaction_fn(geom_proj, node_proj)

        if self.num_experts > 1 and exists(expert_ids):
            messages = self.message_mlp(interaction, expert_ids[dst])
        else:
            messages = self.message_mlp(interaction)

        # edge taper and rescale (eq. S3)

        edge_taper = self.edge_taper(edge_dist, self.cutoff)
        messages = einx.multiply('e, e d -> e d', edge_taper, messages)
        delta_scalar, charge_flow, vector_coeffs = unpack(messages, node_packed_shape, 'e *')

        delta_scalar = self.scalar_message_scale * delta_scalar
        charge_flow = self.charge_flow_scale * charge_flow
        vector_coeffs = self.vector_coeff_bound * (self.vector_message_scale * vector_coeffs).tanh()

        # sparse node aggregation updates (eq. S5, S6, S7)

        scalar_base = scalar_feats if add_scalar_residual else torch.zeros_like(scalar_feats)
        scalar_feats = scalar_base.index_add(0, dst, delta_scalar)

        net_charge_flow = scalar_feats.new_zeros(num_total_atoms)
        net_charge_flow = net_charge_flow.index_add(0, dst, charge_flow).index_add(0, src, -charge_flow)
        virtual_charges = einx.subtract('n c, n -> n c', virtual_charges, net_charge_flow / num_vector_channels)

        vec_updates = einx.multiply('e c, e c x -> e c x', vector_coeffs, nuclear_virtual_disp)
        vector_feats = vector_feats.index_add(0, dst, vec_updates)

        return scalar_feats, vector_feats, virtual_charges

class EGNNTrunk(Module):
    def __init__(
        self,
        *,
        dim = 64,
        depth: int | None = None,
        cutoffs: float | tuple[float, ...] | list[float] | None = None,
        num_vector_channels = 8,
        num_radial_basis = 16,
        mlp_hidden_dims: tuple[int, ...] = (256, 128),
        radial_envelope_exponent = 6,
        edge_taper_exponent = 2,
        message_scale = 1e-2,
        scalar_message_scale: float | None = None,
        charge_flow_scale: float | None = None,
        vector_message_scale: float | None = None,
        vector_coeff_bound = 0.5,
        moe_atomic_nums: int | tuple[int | tuple[int, ...], ...] | None = (HYDROGEN_ATOMIC_NUM,),
        use_pyg: bool | None = None,
        cutoff_envelope_fn: Callable | tuple[Callable | None, Callable | None] | None = None,
        interaction_fn: Callable | None = None,
        use_segment_ids = False,
        prenorm = False,
        use_attn_res = False,
        attn_res_vectors = False
    ):
        super().__init__()
        cutoffs = resolve_cutoffs(cutoffs, depth = depth)
        moe_groups = resolve_moe_atomic_nums(moe_atomic_nums)

        use_attn_res = use_attn_res or attn_res_vectors

        self.depth = len(cutoffs)
        self.cutoffs = cutoffs
        self.moe_atomic_nums = moe_groups
        self.num_experts = len(moe_groups) + 1
        self.use_pyg = use_pyg
        self.use_segment_ids = use_segment_ids
        self.use_attn_res = use_attn_res
        self.attn_res_vectors = attn_res_vectors

        pairs = sorted(
            (z, expert_id)
            for expert_id, group in enumerate(moe_groups, start = 1)
            for z in group
        )
        keys, values = zip(*pairs) if pairs else ((), ())
        self.register_buffer('moe_keys', tensor(keys, dtype = torch.long), persistent = False)
        self.register_buffer('moe_values', tensor(values, dtype = torch.long), persistent = False)

        self.layers = ModuleList([
            EGNNLayer(
                dim = dim,
                num_vector_channels = num_vector_channels,
                num_radial_basis = num_radial_basis,
                cutoff = cutoff,
                mlp_hidden_dims = mlp_hidden_dims,
                radial_envelope_exponent = radial_envelope_exponent,
                edge_taper_exponent = edge_taper_exponent,
                message_scale = message_scale,
                scalar_message_scale = scalar_message_scale,
                charge_flow_scale = charge_flow_scale,
                vector_message_scale = vector_message_scale,
                vector_coeff_bound = vector_coeff_bound,
                num_experts = self.num_experts,
                cutoff_envelope_fn = cutoff_envelope_fn,
                interaction_fn = interaction_fn,
                use_segment_ids = use_segment_ids,
                prenorm = prenorm
            )
            for cutoff in cutoffs
        ])

        self.attn_res_layers = ModuleList([
            AttentionResidual(
                dim = dim,
                num_vectors = num_vector_channels if attn_res_vectors else 0
            ) if use_attn_res else None
            for _ in range(self.depth)
        ])

        self.final_scalar_norm = RMSNorm(dim, eps = 1e-6) if prenorm else None

    def route_species(self, species: Tensor | None):
        if self.num_experts == 1 or not exists(species):
            return None

        species_flat = rearrange(species, 'b n -> (b n)').to(self.moe_keys.dtype)
        idx = torch.searchsorted(self.moe_keys, species_flat).clamp(max = self.moe_keys.numel() - 1)
        return where(self.moe_keys[idx] == species_flat, self.moe_values[idx], 0)

    def forward(
        self,
        scalar_feats: Tensor,
        vector_feats: Tensor,
        core_charges: Tensor,
        virtual_charges: Tensor,
        coords: Tensor,
        species: Tensor | None = None,
        mask: Tensor | None = None,
        segment_ids: Tensor | None = None
    ):
        assert exists(segment_ids) == self.use_segment_ids, 'segment_ids must be passed if and only if use_segment_ids is True'

        if self.depth == 0:
            return scalar_feats, vector_feats, virtual_charges

        batch, num_atoms = shape(scalar_feats, '[b n] d')

        coords_flat, scalar_flat, vector_flat, core_flat, virtual_flat = (
            rearrange(t, 'b n ... -> (b n) ...')
            for t in (coords, scalar_feats, vector_feats, core_charges, virtual_charges)
        )

        expert_ids = self.route_species(species)
        segment_flat = rearrange(segment_ids, 'b n -> (b n)', b = batch, n = num_atoms) if exists(segment_ids) else None

        # build radius graph once at max cutoff and filter per unique layer cutoff

        edge_index = build_radius_graph(
            coords,
            cutoff = max(self.cutoffs),
            mask = mask,
            use_pyg = self.use_pyg
        )

        src, dst = edge_index
        edge_disp = coords_flat[dst] - coords_flat[src]
        edge_dist = safe_norm(edge_disp)

        def edges_within(cutoff):
            keep = edge_dist < cutoff
            return edge_index[:, keep], edge_disp[keep], edge_dist[keep]

        graph_cache = {cutoff: edges_within(cutoff) for cutoff in set(self.cutoffs)}

        hiddens = [scalar_flat]
        vector_hiddens = [vector_flat] if self.attn_res_vectors else None

        for layer, cutoff, attn_res in zip(self.layers, self.cutoffs, self.attn_res_layers):
            scalar_flat, vector_flat, virtual_flat = layer(
                scalar_flat,
                vector_flat,
                core_flat,
                virtual_flat,
                *graph_cache[cutoff],
                expert_ids = expert_ids,
                segment_ids = segment_flat,
                add_scalar_residual = not exists(attn_res)
            )

            if not exists(attn_res):
                continue

            hiddens.append(scalar_flat)

            if not exists(vector_hiddens):
                scalar_flat = attn_res(hiddens)
                continue

            vector_hiddens.append(vector_flat)
            scalar_flat, vector_flat = attn_res(hiddens, vector_hiddens)

        if exists(self.final_scalar_norm):
            scalar_flat = self.final_scalar_norm(scalar_flat)

        return tuple(
            rearrange(t, '(b n) ... -> b n ...', b = batch, n = num_atoms)
            for t in (scalar_flat, vector_flat, virtual_flat)
        )

class PENNe(Module):
    def __init__(
        self,
        *,
        num_species = 100,
        dim = 64,
        depth: int | None = None,
        cutoffs: float | tuple[float, ...] | list[float] | None = None,
        num_vector_channels = 8,
        num_virtual_sites = 4,
        num_radial_basis = 16,
        mlp_hidden_dims: tuple[int, ...] = (256, 128),
        radial_envelope_exponent = 6,
        edge_taper_exponent = 2,
        message_scale = 1e-2,
        scalar_message_scale: float | None = None,
        charge_flow_scale: float | None = None,
        vector_message_scale: float | None = None,
        vector_coeff_bound = 0.5,
        moe_atomic_nums: int | tuple[int | tuple[int, ...], ...] | None = (HYDROGEN_ATOMIC_NUM,),
        use_pyg: bool | None = None,
        cutoff_envelope_fn: Callable | tuple[Callable | None, Callable | None] | None = None,
        interaction_fn: Callable | None = None,
        use_segment_ids = False,
        prenorm = False,
        use_attn_res = False,
        attn_res_vectors = False,
        trunk: Module | None = None,
        virtual_site_cap = 0.8,
        init_core_charge = 1.0,
        init_polarizability = 1.0,
        polarizability_delta_scale = 0.1,
        polarizability_range: tuple[float, float] = (1e-3, 7.0),
        c6_log_offset = 4.5,
        c6_log_scale = 7.0,
        core_charge_quad_scale = 2.0,
        core_charge_offset = 1.0,
        core_charge_alpha_offset = 0.2,
        width_range: tuple[float, float] = (0.01, 0.2),
        coulomb_const = COULOMB_CONST,
        coulomb_clamp = 0.1,
        dispersion_softening = 6.0,
        sigma_pol = 6.0,
        spring_cap = 1.0,
        min_spring_const = 1e-8,
        scf_max_iter = 50,
        scf_tol = 1e-7,
        scf_damping = 0.5,
        scf_anderson_depth = 8,
        polarizable = True
    ):
        super().__init__()
        self.num_vector_channels = num_vector_channels
        self.num_virtual_sites = num_virtual_sites
        self.num_particles_per_atom = NUM_CORES + num_virtual_sites
        self.virtual_site_cap = virtual_site_cap
        self.polarizability_delta_scale = polarizability_delta_scale
        self.polarizability_range = polarizability_range
        self.c6_log_offset = c6_log_offset
        self.c6_log_scale = c6_log_scale
        self.core_charge_quad_scale = core_charge_quad_scale
        self.core_charge_offset = core_charge_offset
        self.core_charge_alpha_offset = core_charge_alpha_offset
        self.width_range = width_range
        self.polarizable = polarizable

        # per-species parameters before message passing (section S1.2)

        self.species_embed = Embedding(num_species, dim)
        self.species_core_charge = Parameter(torch.full((num_species,), init_core_charge))
        self.species_polarizability = Parameter(torch.full((num_species,), init_polarizability))
        self.species_width_logit = Parameter(torch.zeros(num_species))

        # equivariant message passing trunk

        if not exists(trunk):
            trunk = EGNNTrunk(
                dim = dim,
                depth = depth,
                cutoffs = cutoffs,
                num_vector_channels = num_vector_channels,
                num_radial_basis = num_radial_basis,
                mlp_hidden_dims = mlp_hidden_dims,
                radial_envelope_exponent = radial_envelope_exponent,
                edge_taper_exponent = edge_taper_exponent,
                message_scale = message_scale,
                scalar_message_scale = scalar_message_scale,
                charge_flow_scale = charge_flow_scale,
                vector_message_scale = vector_message_scale,
                vector_coeff_bound = vector_coeff_bound,
                moe_atomic_nums = moe_atomic_nums,
                use_pyg = use_pyg,
                cutoff_envelope_fn = cutoff_envelope_fn,
                interaction_fn = interaction_fn,
                use_segment_ids = use_segment_ids,
                prenorm = prenorm,
                use_attn_res = use_attn_res,
                attn_res_vectors = attn_res_vectors
            )

        self.trunk = trunk

        # readout (section S1.5; no mixture of experts)

        readout_dim_in = dim + NUM_CORES + 2 * num_vector_channels
        self.readout_mlp = MLP(readout_dim_in, *mlp_hidden_dims, len(READOUT_SCALARS), activation = GELU())
        self.to_virtual_sites = LinearNoBias(num_vector_channels, num_virtual_sites)

        # explicit nonbonded physics terms (section S1.6)

        self.coulomb_energy = partial(
            coulomb_energy,
            coulomb_const = coulomb_const,
            clamp_dist = coulomb_clamp
        )

        self.dispersion_energy = partial(
            dispersion_energy,
            softening_radius = dispersion_softening
        )

        self.polarization_energy = partial(
            polarization_energy,
            coulomb_const = coulomb_const,
            sigma_pol = sigma_pol,
            spring_cap = spring_cap,
            min_spring_const = min_spring_const,
            max_iter = scf_max_iter,
            tol = scf_tol,
            damping = scf_damping,
            anderson_depth = scf_anderson_depth
        )

    @property
    def cutoffs(self):
        return getattr(self.trunk, 'cutoffs', None)

    @property
    def depth(self):
        return getattr(self.trunk, 'depth', None)

    @property
    def num_experts(self):
        return getattr(self.trunk, 'num_experts', None)

    @maybe_return('forces', 'intermediates', primary = 'energy')
    def forward(
        self,
        species: Tensor,
        coords: Tensor,
        resonant_charges: Tensor | None = None,
        mask: Tensor | None = None,
        segment_ids: Tensor | None = None,
        return_forces = False,
        return_intermediates = False
    ):
        if return_forces and not coords.requires_grad:
            coords = coords.detach().requires_grad_(True)

        batch, num_atoms = shape(species, '[b n]')
        coord_dim = size(coords, 'b n [x]', b = batch, n = num_atoms)

        # initial features (section S1.2)

        scalar_feats = self.species_embed(species)
        init_core_charges = self.species_core_charge[species]
        init_polarizability = self.species_polarizability[species]
        virtual_widths = sigmoid_range(self.species_width_logit[species], *self.width_range)

        init_total_charges = resonant_charges if exists(resonant_charges) else torch.zeros_like(init_core_charges)
        virtual_charges = repeat(
            (init_total_charges - init_core_charges) / self.num_vector_channels,
            'b n -> b n c',
            c = self.num_vector_channels
        )

        vector_feats = torch.zeros(
            (batch, num_atoms, self.num_vector_channels, coord_dim),
            **device_dtype(coords)
        )

        # message passing (sections S1.3, S1.4)

        scalar_feats, vector_feats, virtual_charges = self.trunk(
            scalar_feats,
            vector_feats,
            init_core_charges,
            virtual_charges,
            coords,
            species = species,
            mask = mask,
            segment_ids = segment_ids
        )

        # readout (section S1.5)

        vector_norms = safe_norm(vector_feats)
        readout_in, _ = pack([scalar_feats, vector_norms, init_core_charges, virtual_charges], 'b n *')

        short_range_energy, mbd_energy, raw_core_charge, raw_c6, raw_polarizability = rearrange(
            self.readout_mlp(readout_in),
            'b n s -> s b n'
        )

        virtual_site_disp = einsum(vector_feats, self.to_virtual_sites.weight, 'b n c x, k c -> b n k x')
        virtual_site_disp = cap_vector_norm(virtual_site_disp, self.virtual_site_cap)

        c6 = (self.c6_log_offset + self.c6_log_scale * raw_c6.tanh()).exp()
        polarizability = (init_polarizability + self.polarizability_delta_scale * raw_polarizability).clamp(*self.polarizability_range)

        core_charges = (
            self.core_charge_quad_scale * raw_core_charge.square()
            + self.core_charge_offset
            + self.core_charge_alpha_offset * polarizability
        )

        total_virtual_charge = reduce(virtual_charges, 'b n c -> b n', 'sum')
        virtual_site_charges = (total_virtual_charge - (core_charges - init_core_charges)) / self.num_virtual_sites

        if exists(mask):
            short_range_energy, mbd_energy, core_charges, virtual_site_charges = (
                where(mask, t, 0.)
                for t in (short_range_energy, mbd_energy, core_charges, virtual_site_charges)
            )

        # explicit nonbonded physics energies (section S1.6)

        site_pos = einx.add('b n x, b n k x -> b n k x', coords, virtual_site_disp)

        all_pos = flatten_particle_pos(coords, site_pos)
        all_charges = flatten_particle_scalars(core_charges, virtual_site_charges, self.num_virtual_sites)
        all_widths = flatten_particle_scalars(torch.zeros_like(core_charges), virtual_widths, self.num_virtual_sites)
        diff_atom_mask = interatomic_mask(num_atoms, self.num_particles_per_atom, device = coords.device)

        _, nuclear_dist = pairwise_disp_and_dist(coords)
        _, all_dist = pairwise_disp_and_dist(all_pos)

        e_coul = self.coulomb_energy(all_dist, all_charges, all_widths, diff_atom_mask)
        e_disp = self.dispersion_energy(nuclear_dist, c6, mask = mask)

        e_pol, drude_disp = torch.zeros_like(e_coul), None

        if self.polarizable:
            e_pol, drude_disp = self.polarization_energy(
                coords,
                site_pos,
                virtual_site_charges,
                polarizability,
                all_dist,
                all_charges,
                diff_atom_mask,
                differentiable_adjoint = self.training,
                return_drude_disp = True
            )

        # total energy (eq. 1)

        e_short = reduce(short_range_energy, 'b n -> b', 'sum')
        e_mbd = reduce(mbd_energy, 'b n -> b', 'sum')

        energies = EnergyBreakdown(e_short, e_coul, e_pol, e_disp, e_mbd)
        energy = e_short + e_coul + e_pol + e_disp + e_mbd

        forces = None

        if return_forces:
            grad_coords, = grad(energy.sum(), coords, create_graph = self.training)
            forces = -grad_coords

        intermediates = None

        if return_intermediates:
            drude_disp = drude_disp if exists(drude_disp) else torch.zeros_like(site_pos)

            intermediates = PENNeIntermediates(
                coords = coords,
                scalar_feats = scalar_feats,
                vector_feats = vector_feats,
                virtual_site_disp = virtual_site_disp,
                virtual_site_coords = site_pos,
                drude_disp = drude_disp,
                relaxed_virtual_site_coords = site_pos + drude_disp,
                core_charges = core_charges,
                virtual_site_charges = virtual_site_charges,
                virtual_site_widths = virtual_widths,
                c6 = c6,
                polarizability = polarizability,
                energies = energies
            )

        return energy, forces, intermediates

# experimental preset with C2 cutoff, bilinear interaction, decoupled charge-flow scale, scalar prenorm, and attention residuals

ExperimentalPENNe = partial(
    PENNe,
    cutoff_envelope_fn = c2_cutoff_envelope,
    interaction_fn = bilinear_interaction,
    message_scale = 1e-1,
    charge_flow_scale = 1e-2,
    prenorm = True,
    use_attn_res = True
)
