from __future__ import annotations
from functools import partial
from math import pi

import torch
from torch import arange, Tensor
from torch.autograd import grad
from torch.nn import Module, ModuleList, Linear, Embedding, Parameter, GELU
import torch.nn.functional as F

# einstein notation

# b - batch
# n, i, j - atoms (center, neighbor)
# d - scalar feature dimension
# x - spatial coordinates (3)
# c - vector channels (c1, c2 for virtual-site pairs)
# k - virtual sites
# m - particles per atom (core + virtual sites)
# a, p - flattened virtual sites / particles
# f - radial basis functions
# s - readout scalar terms

import einx
from einops import rearrange, repeat, reduce, einsum, pack, unpack

from torch_einops_utils import device_dtype, exclusive_cumprod, Sequential
from torch_einops_utils.shape import shape, size

from x_mlps_pytorch import MLP

# constants

NUM_CORES = 1

READOUT_SCALARS = (
    'short_range_energy',
    'mbd_energy',
    'core_charge',
    'c6',
    'polarizability'
)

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

def eval_poly(x, coeffs):
    powers = exclusive_cumprod(repeat(x, '... -> ... p', p = len(coeffs)))
    return einsum(powers, x.new_tensor(coeffs), '... p, p -> ...')

def poly_deriv_coeffs(coeffs, *, start_power = 1):
    _, *higher_coeffs = coeffs
    return tuple(power * coeff for power, coeff in enumerate(higher_coeffs, start = start_power))

def sigmoid_range(t, low, high):
    return low + (high - low) * t.sigmoid()

def safe_norm(t):
    sq = reduce(t.square(), '... x -> ...', 'sum')
    is_zero = ~sq.bool()
    safe_sq = torch.where(is_zero, torch.ones_like(sq), sq)
    return torch.where(is_zero, torch.zeros_like(sq), safe_sq.sqrt())

def pairwise_disp_and_dist(pos_a, pos_b = None):
    pos_b = default(pos_b, pos_a)
    disp = einx.subtract('b i x, b j x -> b i j x', pos_a, pos_b)
    return disp, safe_norm(disp)

def off_diagonal_mask(num_atoms, device):
    return ~torch.eye(num_atoms, device = device, dtype = torch.bool)

def interatomic_mask(num_atoms, sites_per_atom_a, sites_per_atom_b = None, *, device):
    sites_per_atom_b = default(sites_per_atom_b, sites_per_atom_a)
    atom_idx = arange(num_atoms, device = device)
    idx_a = repeat(atom_idx, 'n -> (n m1)', m1 = sites_per_atom_a)
    idx_b = repeat(atom_idx, 'n -> (n m2)', m2 = sites_per_atom_b)
    return einx.not_equal('p1, p2 -> p1 p2', idx_a, idx_b)

def flatten_particle_pos(core_pos, site_pos):
    packed, _ = pack([core_pos, site_pos], 'b n * x')
    return rearrange(packed, 'b n m x -> b (n m) x')

def flatten_particle_scalars(core_vals, site_vals, num_virtual_sites):
    site_vals = repeat(site_vals, 'b n -> b n k', k = num_virtual_sites)
    packed, _ = pack([core_vals, site_vals], 'b n *')
    return rearrange(packed, 'b n m -> b (n m)')

def cap_vector_norm(vectors, max_norm):
    norms = safe_norm(vectors)
    is_zero = ~norms.bool()
    ones = torch.ones_like(norms)
    safe_norms = torch.where(is_zero, ones, norms)
    scale = torch.where(is_zero, ones, norms.tanh() / safe_norms)
    return max_norm * einx.multiply('..., ... x -> ... x', scale, vectors)

def cutoff_envelope(distances, *, cutoff, exponent):
    return F.relu(torch.ones_like(distances) - distances / cutoff).pow(exponent)

# nonbonded physics terms

def electrostatic_energy(
    kernel,
    charges,
    pair_mask,
    *,
    coulomb_const = 332.06,
    pair_factor = 0.5
):
    charge_prod = einx.multiply('b i, b j -> b i j', charges, charges)
    pair_terms = einx.multiply('i j, b i j -> b i j', pair_mask.to(kernel.dtype), charge_prod * kernel)
    return pair_factor * coulomb_const * reduce(pair_terms, 'b i j -> b', 'sum')

def coulomb_kernel(
    distances,
    widths,
    *,
    clamp_dist = 0.1,
    damping_coeffs: tuple[float, ...] = (1.0, 11 / 16, 3 / 16, 1 / 48),
    rms_factor = 0.5
):
    clamped = distances.clamp(min = clamp_dist)
    ones = torch.ones_like(clamped)

    is_diffuse = widths.bool()
    both_diffuse = einx.logical_and('b i, b j -> b i j', is_diffuse, is_diffuse)
    any_diffuse = einx.logical_or('b i, b j -> b i j', is_diffuse, is_diffuse)

    width_sq = widths.square()
    width_sq_avg = einx.add('b i, b j -> b i j', width_sq, width_sq) * rms_factor
    width_sum = einx.add('b i, b j -> b i j', widths, widths)

    rms_width = torch.where(both_diffuse, width_sq_avg, ones).sqrt()
    pair_width = torch.where(both_diffuse, rms_width, width_sum)

    scaled = clamped / torch.where(any_diffuse, pair_width, ones)
    damping = ones - eval_poly(scaled, damping_coeffs) * (-scaled).exp()

    return clamped.reciprocal() * torch.where(any_diffuse, damping, ones)

def coulomb_energy(
    distances,
    charges,
    widths,
    pair_mask,
    *,
    coulomb_const = 332.06,
    clamp_dist = 0.1
):
    kernel = coulomb_kernel(distances, widths, clamp_dist = clamp_dist)
    return electrostatic_energy(kernel, charges, pair_mask, coulomb_const = coulomb_const)

def soft_coulomb_kernel(
    distances,
    *,
    sigma_pol = 6.0,
    poly_coeffs: tuple[float, ...] = (15 / 8, -5 / 4, 3 / 8)
):
    x = (distances / sigma_pol).square()
    near = eval_poly(x, poly_coeffs) / sigma_pol

    is_near = distances < sigma_pol
    far = torch.where(is_near, torch.ones_like(distances), distances).reciprocal()
    return torch.where(is_near, near, far)

def soft_coulomb_force_factor(
    distances,
    *,
    sigma_pol = 6.0,
    poly_coeffs: tuple[float, ...] = (15 / 8, -5 / 4, 3 / 8),
    deriv_scale = -2.0,
    far_power = 3
):
    x = (distances / sigma_pol).square()
    dp_dx = eval_poly(x, poly_deriv_coeffs(poly_coeffs))
    near = deriv_scale * dp_dx / (sigma_pol ** far_power)

    is_near = distances < sigma_pol
    far = torch.where(is_near, torch.ones_like(distances), distances).pow(far_power).reciprocal()
    return torch.where(is_near, near, far)

def spring_energy(
    drude_disp,
    spring_const,
    *,
    spring_cap = 1.0,
    eps = 1e-12
):
    disp_sq = reduce(drude_disp.square(), 'b n k x -> b n k', 'sum')
    ones = torch.ones_like(disp_sq)
    cap_sq = spring_cap * spring_cap
    ratio = (ones - disp_sq / cap_sq).clamp(min = eps)

    site_energy = einx.multiply('b n, b n k -> b n k', spring_const * cap_sq, ones - ratio.sqrt())
    return reduce(site_energy, 'b n k -> b', 'sum')

def dispersion_energy(
    nuclear_dist,
    c6,
    *,
    softening_radius = 6.0,
    softening_coeffs: tuple[float, ...] = (3 / 8, 6 / 8, -1 / 8),
    harmonic_mean_factor = 2.0,
    dispersion_power = 6,
    pair_factor = 0.5
):
    num_atoms = size(nuclear_dist, 'b [i] j')
    off_diag = off_diagonal_mask(num_atoms, nuclear_dist.device)

    u_sq = (nuclear_dist / softening_radius).square()
    soft_dist = softening_radius * eval_poly(u_sq, softening_coeffs)
    eff_dist = torch.where(nuclear_dist < softening_radius, soft_dist, nuclear_dist)

    c6_pair = harmonic_mean_factor * einx.multiply('b i, b j -> b i j', c6, c6) / einx.add('b i, b j -> b i j', c6, c6)

    safe_dist = einx.where('i j, b i j, b i j', off_diag, eff_dist, torch.ones_like(eff_dist))
    inv_r_pow = einx.where('i j, b i j, b i j', off_diag, safe_dist.pow(dispersion_power).reciprocal(), torch.zeros_like(eff_dist))

    return -pair_factor * reduce(c6_pair * inv_r_pow, 'b i j -> b', 'sum')

@torch.no_grad()
def relax_drude_sites(
    coords,
    site_pos,
    all_charges,
    virtual_charges,
    spring_const,
    *,
    coulomb_const = 332.06,
    sigma_pol = 6.0,
    spring_cap = 1.0,
    max_iter = 50,
    tol = 1e-7,
    damping = 0.5
):
    num_atoms, num_virtual_sites = shape(site_pos, 'b [n k] x')
    num_particles_per_atom = size(all_charges, 'b [p]') // num_atoms

    drude_disp = torch.zeros_like(site_pos)
    diff_atom_mask = interatomic_mask(num_atoms, num_virtual_sites, num_particles_per_atom, device = site_pos.device)

    field_to_disp = coulomb_const * virtual_charges / spring_const
    cap_sq = spring_cap * spring_cap

    for _ in range(max_iter):
        relaxed_sites = site_pos + drude_disp

        all_pos = flatten_particle_pos(coords, relaxed_sites)
        sites_flat = rearrange(relaxed_sites, 'b n k x -> b (n k) x')
        disp_vec, dist = pairwise_disp_and_dist(sites_flat, all_pos)

        force_factor = einx.multiply(
            'a p, b a p -> b a p',
            diff_atom_mask.to(dist.dtype),
            soft_coulomb_force_factor(dist, sigma_pol = sigma_pol)
        )

        raw_field = einsum(force_factor, all_charges, disp_vec, 'b a p, b p, b a p x -> b a x')
        raw_field = rearrange(raw_field, 'b (n k) x -> b n k x', n = num_atoms, k = num_virtual_sites)

        harmonic_disp = einx.multiply('b n, b n k x -> b n k x', field_to_disp, raw_field)
        harmonic_disp_sq = reduce(harmonic_disp.square(), 'b n k x -> b n k', 'sum')
        disp_scale = (torch.ones_like(harmonic_disp_sq) + harmonic_disp_sq / cap_sq).rsqrt()

        target_disp = einx.multiply('b n k x, b n k -> b n k x', harmonic_disp, disp_scale)
        next_disp = torch.lerp(drude_disp, target_disp, damping)

        converged = safe_norm(next_disp - drude_disp).max() < tol
        drude_disp = next_disp

        if converged:
            break

    return drude_disp

def polarization_energy(
    coords,
    site_pos,
    virtual_charges,
    polarizability,
    unrelaxed_dist,
    all_charges,
    diff_atom_mask,
    *,
    coulomb_const = 332.06,
    sigma_pol = 6.0,
    spring_cap = 1.0,
    min_spring_const = 1e-8,
    max_iter = 50,
    tol = 1e-7,
    damping = 0.5
):
    num_virtual_sites = size(site_pos, 'b n [k] x')

    spring_const = (
        num_virtual_sites * virtual_charges.square() * coulomb_const / polarizability
    ).clamp(min = min_spring_const)

    drude_disp = relax_drude_sites(
        coords,
        site_pos,
        all_charges,
        virtual_charges,
        spring_const,
        coulomb_const = coulomb_const,
        sigma_pol = sigma_pol,
        spring_cap = spring_cap,
        max_iter = max_iter,
        tol = tol,
        damping = damping
    )

    relaxed_pos = flatten_particle_pos(coords, site_pos + drude_disp)
    _, relaxed_dist = pairwise_disp_and_dist(relaxed_pos)

    delta_soft_kernel = (
        soft_coulomb_kernel(relaxed_dist, sigma_pol = sigma_pol)
        - soft_coulomb_kernel(unrelaxed_dist, sigma_pol = sigma_pol)
    )

    e_soft_delta = electrostatic_energy(delta_soft_kernel, all_charges, diff_atom_mask, coulomb_const = coulomb_const)
    e_spring = spring_energy(drude_disp, spring_const, spring_cap = spring_cap)

    return e_soft_delta + e_spring

# classes

class FourierRadialBasis(Module):
    def __init__(
        self,
        num_basis,
        *,
        cutoff,
        envelope_exponent = 6,
        first_freq = 1.0
    ):
        super().__init__()
        self.cutoff = cutoff
        self.envelope = partial(cutoff_envelope, cutoff = cutoff, exponent = envelope_exponent)

        freqs = torch.linspace(first_freq, num_basis, num_basis)
        self.register_buffer('freqs', freqs, persistent = False)

    def forward(self, distances):
        envelope = self.envelope(distances)
        angles = einx.multiply('..., f -> ... f', distances * (pi / self.cutoff), self.freqs)
        return einx.multiply('... f, ... -> ... f', angles.sin(), envelope)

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
        vector_coeff_bound = 0.5
    ):
        super().__init__()
        self.message_scale = message_scale
        self.vector_coeff_bound = vector_coeff_bound

        self.radial_basis = FourierRadialBasis(
            num_radial_basis,
            cutoff = cutoff,
            envelope_exponent = radial_envelope_exponent
        )

        self.edge_taper = partial(cutoff_envelope, cutoff = cutoff, exponent = edge_taper_exponent)

        dim_interaction, *mlp_rest_dims = mlp_hidden_dims
        dim_node = dim + NUM_CORES + num_vector_channels

        self.to_nuclear_pair = Linear(num_radial_basis, dim_interaction, bias = False)
        self.to_nuclear_virtual = Linear(num_vector_channels * num_radial_basis, dim_interaction, bias = False)
        self.to_virtual_virtual = Linear(num_vector_channels * num_vector_channels, dim_interaction, bias = False)
        self.to_center_node = Linear(dim_node, dim_interaction, bias = False)
        self.to_neighbor_node = Linear(dim_node, dim_interaction)

        self.message_mlp = Sequential(
            GELU(),
            MLP(dim_interaction, *mlp_rest_dims, dim_node, activation = GELU())
        )

    def forward(
        self,
        scalar_feats,
        vector_feats,
        core_charges,
        virtual_charges,
        nuclear_disp,
        nuclear_dist
    ):
        num_atoms = size(scalar_feats, 'b [n] d')
        num_vector_channels = size(vector_feats, 'b n [c] x')

        # pairwise virtual-site geometry (eq. S1)

        nuclear_virtual_disp = einx.add('b i j x, b i c x -> b i j c x', nuclear_disp, vector_feats)
        nuclear_virtual_dist = safe_norm(nuclear_virtual_disp)

        virtual_virtual_disp = einx.subtract('b i j c1 x, b j c2 x -> b i j c1 c2 x', nuclear_virtual_disp, vector_feats)
        virtual_virtual_dist = safe_norm(virtual_virtual_disp)
        rel_virtual_virtual_dist = einx.subtract('b i j c1 c2, b i j -> b i j c1 c2', virtual_virtual_dist, nuclear_dist)

        # fourier radial basis (eq. S2)

        nuclear_basis = self.radial_basis(nuclear_dist)
        nuclear_virtual_basis = rearrange(self.radial_basis(nuclear_virtual_dist), 'b i j c f -> b i j (c f)')
        rel_virtual_virtual_dist = rearrange(rel_virtual_virtual_dist, 'b i j c1 c2 -> b i j (c1 c2)')

        # interaction space and message mlp (eq. S4)

        node_feats, node_packed_shape = pack([scalar_feats, core_charges, virtual_charges], 'b n *')

        interaction = (
            self.to_nuclear_pair(nuclear_basis)
            + self.to_nuclear_virtual(nuclear_virtual_basis)
            + self.to_virtual_virtual(rel_virtual_virtual_dist)
            + einx.add('b i d, b j d -> b i j d', self.to_center_node(node_feats), self.to_neighbor_node(node_feats))
        )

        messages = self.message_mlp(interaction)

        # edge taper and rescale (eq. S3)

        off_diag = off_diagonal_mask(num_atoms, scalar_feats.device)
        edge_taper = self.edge_taper(nuclear_dist)
        edge_taper = einx.multiply('i j, b i j -> b i j', off_diag.to(edge_taper.dtype), edge_taper)

        messages = self.message_scale * einx.multiply('b i j, b i j d -> b i j d', edge_taper, messages)
        delta_scalar, charge_flow, vector_coeffs = unpack(messages, node_packed_shape, 'b i j *')
        vector_coeffs = self.vector_coeff_bound * vector_coeffs.tanh()

        # updates (eq. S5, S6, S7)

        scalar_feats = scalar_feats + reduce(delta_scalar, 'b i j d -> b i d', 'sum')

        antisym_charge_flow = charge_flow - rearrange(charge_flow, 'b i j -> b j i')
        charge_transfer = reduce(antisym_charge_flow, 'b i j -> b i', 'sum') / num_vector_channels
        virtual_charges = einx.subtract('b n c, b n -> b n c', virtual_charges, charge_transfer)

        vector_feats = vector_feats + einsum(vector_coeffs, nuclear_virtual_disp, 'b i j c, b i j c x -> b i c x')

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
        vector_coeff_bound = 0.5
    ):
        super().__init__()
        cutoffs = resolve_cutoffs(cutoffs, depth = depth)

        self.depth = len(cutoffs)
        self.cutoffs = cutoffs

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
                vector_coeff_bound = vector_coeff_bound
            )
            for cutoff in cutoffs
        ])

    def forward(
        self,
        scalar_feats,
        vector_feats,
        core_charges,
        virtual_charges,
        coords
    ):
        nuclear_disp, nuclear_dist = pairwise_disp_and_dist(coords)

        for layer in self.layers:
            scalar_feats, vector_feats, virtual_charges = layer(
                scalar_feats,
                vector_feats,
                core_charges,
                virtual_charges,
                nuclear_disp,
                nuclear_dist
            )

        return scalar_feats, vector_feats, virtual_charges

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
        vector_coeff_bound = 0.5,
        trunk: Module | None = None,
        virtual_site_cap = 0.8,
        init_polarizability = 1.0,
        polarizability_delta_scale = 0.1,
        polarizability_range: tuple[float, float] = (1e-3, 7.0),
        c6_log_offset = 4.5,
        c6_log_scale = 7.0,
        core_charge_quad_scale = 2.0,
        core_charge_offset = 1.0,
        core_charge_alpha_offset = 0.2,
        width_range: tuple[float, float] = (0.01, 0.2),
        coulomb_const = 332.06,
        coulomb_clamp = 0.1,
        dispersion_softening = 6.0,
        sigma_pol = 6.0,
        spring_cap = 1.0,
        min_spring_const = 1e-8,
        scf_max_iter = 50,
        scf_tol = 1e-7,
        scf_damping = 0.5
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

        # per-species parameters before message passing (section S1.2)

        self.species_embed = Embedding(num_species, dim)
        self.species_core_charge = Parameter(torch.randn(num_species))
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
                vector_coeff_bound = vector_coeff_bound
            )

        self.trunk = trunk

        # readout (section S1.5)

        readout_dim_in = dim + NUM_CORES + num_vector_channels + num_vector_channels
        self.readout_mlp = MLP(readout_dim_in, *mlp_hidden_dims, len(READOUT_SCALARS), activation = GELU())
        self.to_virtual_sites = Linear(num_vector_channels, num_virtual_sites, bias = False)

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
            damping = scf_damping
        )

    @property
    def cutoffs(self):
        return getattr(self.trunk, 'cutoffs', None)

    @property
    def depth(self):
        return getattr(self.trunk, 'depth', None)

    def forward(
        self,
        species: Tensor,
        coords: Tensor,
        resonant_charges: Tensor | None = None,
        return_forces = False
    ):
        if return_forces and not coords.requires_grad:
            coords = coords.detach().requires_grad_(True)

        batch, num_atoms = shape(species, '[b n]')
        coord_dim = size(coords, 'b n [x]', b = batch, n = num_atoms)

        # initial features

        scalar_feats = self.species_embed(species)
        init_core_charges = self.species_core_charge[species]
        init_polarizability = self.species_polarizability[species]
        virtual_widths = sigmoid_range(self.species_width_logit[species], *self.width_range)

        init_total_charges = default(resonant_charges, torch.zeros_like(init_core_charges))
        virtual_charges = repeat(
            (init_total_charges - init_core_charges) / self.num_vector_channels,
            'b n -> b n c',
            c = self.num_vector_channels
        )

        vector_feats = torch.zeros(
            (batch, num_atoms, self.num_vector_channels, coord_dim),
            **device_dtype(coords)
        )

        # message passing

        scalar_feats, vector_feats, virtual_charges = self.trunk(
            scalar_feats,
            vector_feats,
            init_core_charges,
            virtual_charges,
            coords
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

        # explicit nonbonded physics energies (section S1.6)

        site_pos = einx.add('b n x, b n k x -> b n k x', coords, virtual_site_disp)

        all_pos = flatten_particle_pos(coords, site_pos)
        all_charges = flatten_particle_scalars(core_charges, virtual_site_charges, self.num_virtual_sites)
        all_widths = flatten_particle_scalars(torch.zeros_like(core_charges), virtual_widths, self.num_virtual_sites)
        diff_atom_mask = interatomic_mask(num_atoms, self.num_particles_per_atom, device = coords.device)

        _, nuclear_dist = pairwise_disp_and_dist(coords)
        _, all_dist = pairwise_disp_and_dist(all_pos)

        e_coul = self.coulomb_energy(all_dist, all_charges, all_widths, diff_atom_mask)
        e_disp = self.dispersion_energy(nuclear_dist, c6)
        e_pol = self.polarization_energy(coords, site_pos, virtual_site_charges, polarizability, all_dist, all_charges, diff_atom_mask)

        # total energy (eq. 1)

        e_short = reduce(short_range_energy, 'b n -> b', 'sum')
        e_mbd = reduce(mbd_energy, 'b n -> b', 'sum')

        energy = e_short + e_coul + e_pol + e_disp + e_mbd

        if not return_forces:
            return energy

        forces, = grad(energy.sum(), coords, create_graph = self.training)
        return energy, -forces
