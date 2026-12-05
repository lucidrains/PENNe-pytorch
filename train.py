from __future__ import annotations
from pathlib import Path
import io
import zipfile
import urllib.request

import fire
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F

from accelerate import Accelerator

import einx
from einops import rearrange, repeat
from torch_einops_utils import tree_map_tensor_to_device

from PENNe_pytorch import PENNe, ExperimentalPENNe

# constants

ETHANOL_URL = 'https://www.quantum-machine.org/gdml/data/npz/ethanol_ccsd_t.zip'
ETHANOL_NPZ = 'ethanol_ccsd_t-train.npz'

# data

def load_ethanol(num_samples = 16, data_dir = './data'):
    npz_path = Path(data_dir) / ETHANOL_NPZ

    if not npz_path.exists():
        npz_path.parent.mkdir(parents = True, exist_ok = True)
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ETHANOL_URL).read())) as zf:
            npz_path.write_bytes(zf.read(ETHANOL_NPZ))

    data = np.load(npz_path)

    species = repeat(torch.as_tensor(data['z'], dtype = torch.long), 'n -> b n', b = num_samples)
    coords = torch.as_tensor(data['R'][:num_samples], dtype = torch.float32)
    energies = rearrange(torch.as_tensor(data['E'][:num_samples], dtype = torch.float32), 'b 1 -> b')
    forces = torch.as_tensor(data['F'][:num_samples], dtype = torch.float32)

    return species, coords, energies, forces

# loss (section S1.7 pairwise monomer energy differences)

def pairwise_energy_loss(pred, target, *, scale = 2.0 ** -0.5):
    num_samples = pred.shape[0]
    if num_samples <= 1:
        return pred.new_zeros(())

    pred_diff = einx.subtract('i, j -> i j', pred, pred) * scale
    target_diff = einx.subtract('i, j -> i j', target, target) * scale
    off_diag = ~torch.eye(num_samples, device = pred.device, dtype = torch.bool)
    return F.mse_loss(pred_diff[off_diag], target_diff[off_diag])

# train

def train(
    num_samples = 16,
    steps = 500,
    lr = 3e-3,
    min_lr = 1e-4,
    weight_decay = 1e-5,
    grad_clip = 1.0,
    dim = 64,
    cutoffs = (6.0, 6.0, 6.0, 4.0),
    experimental = True,
    log_every = 50,
    seed = 42,
    cpu = False
):
    torch.manual_seed(seed)

    accelerator = Accelerator(cpu = cpu)

    species, coords, target_energies, target_forces = tree_map_tensor_to_device(
        load_ethanol(num_samples = num_samples),
        accelerator.device
    )

    model_cls = ExperimentalPENNe if experimental else PENNe
    model = model_cls(dim = dim, cutoffs = cutoffs)
    optimizer = AdamW(model.parameters(), lr = lr, weight_decay = weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max = steps, eta_min = min_lr)

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    accelerator.print(f'overfitting {num_samples} CCSD(T) ethanol conformations on {accelerator.device}')

    for step in range(1, steps + 1):
        optimizer.zero_grad()

        pred_energies, pred_forces = model(species, coords, return_forces = True)

        loss = pairwise_energy_loss(pred_energies, target_energies) + F.mse_loss(pred_forces, target_forces)

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                energy_err = pred_energies - target_energies
                rel_energy_mae = (energy_err - energy_err.mean()).abs().mean().item()
                force_mae = (pred_forces - target_forces).abs().mean().item()

            accelerator.print(f'step {step:4d}/{steps} | loss {loss.item():8.4f} | energy MAE {rel_energy_mae:6.3f} kcal/mol | force MAE {force_mae:6.3f} kcal/(mol*A)')

if __name__ == '__main__':
    fire.Fire(train)
