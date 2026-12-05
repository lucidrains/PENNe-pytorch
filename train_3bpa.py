# /// script
# dependencies = [
#   "PENNe-pytorch",
#   "accelerate",
#   "ema-pytorch",
#   "fire",
#   "tqdm"
# ]
# ///

from __future__ import annotations
from pathlib import Path
import io
import math
import re
import tarfile
import urllib.request

import fire
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator
from ema_pytorch import EMA

import einx
from torch_einops_utils import tree_map_tensor_to_device

from PENNe_pytorch import PENNe, ExperimentalPENNe

# constants

DATASET_URL = 'https://raw.githubusercontent.com/davkovacs/BOTNet-datasets/main/dataset_3BPA.tar.gz'

ATOMIC_NUMS = {'H': 1, 'C': 6, 'N': 7, 'O': 8}

EV_TO_KCAL_MOL = 23.06054783072903
KCAL_MOL_TO_MEV = 1000.0 / EV_TO_KCAL_MOL

TEST_SPLITS = (
    ('300K', 'test_300K.xyz'),
    ('600K', 'test_600K.xyz'),
    ('1200K', 'test_1200K.xyz'),
    ('dihedrals', 'test_dih.xyz')
)

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

# data

def download_3bpa(data_dir: Path):
    if (data_dir / 'train_300K.xyz').exists() and (data_dir / 'test_dih.xyz').exists():
        return

    data_dir.mkdir(parents = True, exist_ok = True)
    raw = urllib.request.urlopen(DATASET_URL, timeout = 60).read()

    with tarfile.open(fileobj = io.BytesIO(raw), mode = 'r:gz') as tf:
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith('.xyz'):
                (data_dir / Path(member.name).name).write_bytes(tf.extractfile(member).read())

def parse_xyz(path: Path):
    lines = path.read_text().splitlines()
    idx, species, coords, energies, forces = 0, [], [], [], []

    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue

        num_atoms = int(line)
        match = re.search(r'energy=([^\s]+)', lines[idx + 1])
        assert exists(match), f'missing energy in {path}'
        energies.append(float(match.group(1)))

        rows = [l.split() for l in lines[idx + 2 : idx + 2 + num_atoms]]
        species.append([ATOMIC_NUMS[r[0]] for r in rows])
        coords.append([[float(x) for x in r[1:4]] for r in rows])
        forces.append([[float(x) for x in r[4:7]] for r in rows])
        idx += num_atoms + 2

    return (
        torch.tensor(species, dtype = torch.long),
        torch.tensor(coords, dtype = torch.float32),
        torch.tensor(energies, dtype = torch.float64),
        torch.tensor(forces, dtype = torch.float32)
    )

def to_kcal_dataset(species, coords, energies_ev, forces_ev, energy_ref_ev):
    energies = ((energies_ev - energy_ref_ev) * EV_TO_KCAL_MOL).float()
    return TensorDataset(species, coords, energies, forces_ev * EV_TO_KCAL_MOL)

# loss (section S1.7 pairwise monomer energy differences)

def pairwise_energy_loss(pred, target, *, scale = 2.0 ** -0.5):
    num_samples = pred.shape[0]
    if num_samples <= 1:
        return pred.new_zeros(())

    pred_diff = einx.subtract('i, j -> i j', pred, pred) * scale
    target_diff = einx.subtract('i, j -> i j', target, target) * scale
    off_diag = ~torch.eye(num_samples, device = pred.device, dtype = torch.bool)
    return F.mse_loss(pred_diff[off_diag], target_diff[off_diag])

# evaluation

def predict(model, dataset, device, batch_size = 32, return_forces = True):
    model.eval()
    pred_e, pred_f = [], []

    for species, coords, *_ in DataLoader(dataset, batch_size = batch_size):
        species, coords = tree_map_tensor_to_device((species, coords), device)

        with torch.set_grad_enabled(return_forces):
            out = model(species, coords, return_forces = return_forces)

        if return_forces:
            pe, pf = out
            pred_f.append(pf.detach().cpu())
        else:
            pe = out

        pred_e.append(pe.detach().cpu())

    return torch.cat(pred_e), (torch.cat(pred_f) if return_forces else None)

def energy_offset(model, train_ds, device, batch_size = 32):
    pred_e, _ = predict(model, train_ds, device, batch_size = batch_size, return_forces = False)
    return (train_ds.tensors[2] - pred_e).mean().item()

def evaluate(model, dataset, offset, device, batch_size = 32):
    pred_e, pred_f = predict(model, dataset, device, batch_size = batch_size)
    e_err = (pred_e + offset - dataset.tensors[2]) * KCAL_MOL_TO_MEV
    f_err = (pred_f - dataset.tensors[3]) * KCAL_MOL_TO_MEV

    return (
        e_err.square().mean().sqrt().item(),
        e_err.abs().mean().item(),
        f_err.square().mean().sqrt().item(),
        f_err.abs().mean().item()
    )

# train

def train(
    data_dir = './data/3bpa',
    epochs = 150,
    batch_size = 15,
    eval_batch_size = 32,
    num_val = 50,
    lr = 3e-3,
    min_lr = 1e-4,
    warmup_epochs = 5,
    weight_decay = 1e-5,
    grad_clip = 1.0,
    energy_weight = 1.0,
    force_weight = 10.0,
    stage2_frac = 0.75,
    stage2_energy_weight = 10.0,
    stage2_force_weight = 2.0,
    ema_decay = 0.99,
    dim = 64,
    cutoffs = (6.0, 6.0, 6.0, 4.0),
    scf_tol = 1e-4,
    polarizable = True,
    experimental = True,
    val_every = 10,
    seed = 42,
    cpu = False,
    save_path = None
):
    torch.manual_seed(seed)

    accelerator = Accelerator(cpu = cpu)
    device = accelerator.device

    data_path = Path(data_dir)
    if accelerator.is_main_process:
        download_3bpa(data_path)
    accelerator.wait_for_everyone()

    # split train_300K.xyz (450 train / 50 val)

    data = parse_xyz(data_path / 'train_300K.xyz')
    perm = torch.randperm(len(data[0]), generator = torch.Generator().manual_seed(seed))
    train_idx, val_idx = perm[num_val:], perm[:num_val]

    energy_ref_ev = data[2][train_idx].mean().item()
    train_ds = to_kcal_dataset(*(t[train_idx] for t in data), energy_ref_ev)
    val_ds = to_kcal_dataset(*(t[val_idx] for t in data), energy_ref_ev)

    train_loader = DataLoader(train_ds, batch_size = batch_size, shuffle = True, drop_last = True)

    # model, optimizer, scheduler, ema

    model_cls = ExperimentalPENNe if experimental else PENNe
    model = model_cls(
        dim = dim,
        cutoffs = cutoffs,
        scf_tol = scf_tol,
        polarizable = polarizable
    )

    optimizer = AdamW(model.parameters(), lr = lr, weight_decay = weight_decay)
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)
    min_lr_ratio = min_lr / lr

    def lr_scale(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_scale)
    ema = EMA(accelerator.unwrap_model(model), beta = ema_decay, update_every = 1, update_after_step = 0)

    num_params = sum(p.numel() for p in model.parameters())
    base_name = 'ExperimentalPENNe' if experimental else 'PENNe'
    variant = base_name if polarizable else f'{base_name}-nonpol'
    accelerator.print(f'training {variant} ({num_params:,} params) on 3BPA ({len(train_ds)} train / {len(val_ds)} val) on {device}')

    stage2_epoch = int(epochs * stage2_frac)
    best_score, best_state = float('inf'), None

    pbar = tqdm(range(1, epochs + 1), disable = not accelerator.is_local_main_process)

    for epoch in pbar:
        model.train()
        in_stage2 = epoch > stage2_epoch
        w_e = stage2_energy_weight if in_stage2 else energy_weight
        w_f = stage2_force_weight if in_stage2 else force_weight

        e_mse = f_mse = 0.0

        for sp_b, coords_b, e_b, f_b in train_loader:
            optimizer.zero_grad()

            pred_e, pred_f = model(sp_b, coords_b, return_forces = True)
            e_loss = pairwise_energy_loss(pred_e, e_b)
            f_loss = F.mse_loss(pred_f, f_b)
            loss = w_e * e_loss + w_f * f_loss

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update()

            e_mse += e_loss.item()
            f_mse += f_loss.item()

        e_mse /= len(train_loader)
        f_mse /= len(train_loader)
        pbar.set_postfix(e_mse = f'{e_mse:.4f}', f_mse = f'{f_mse:.4f}', lr = f'{scheduler.get_last_lr()[0]:.2e}')

        if accelerator.is_main_process and (epoch == 1 or divisible_by(epoch, val_every) or epoch == epochs):
            offset = energy_offset(ema.ema_model, train_ds, device, batch_size = eval_batch_size)
            e_rmse, _, f_rmse, _ = evaluate(ema.ema_model, val_ds, offset, device, batch_size = eval_batch_size)
            score = e_rmse + f_rmse

            marker = ''
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in ema.ema_model.state_dict().items()}
                marker = ' *'

            pbar.write(f'epoch {epoch:3d}/{epochs} | val E RMSE {e_rmse:6.2f} meV | val F RMSE {f_rmse:6.2f} meV/A{marker}')

    if not accelerator.is_main_process:
        return

    # evaluate best EMA checkpoint on all 3BPA splits

    eval_model = ema.ema_model
    if exists(best_state):
        eval_model.load_state_dict(best_state)

    if exists(save_path):
        torch.save(eval_model.state_dict(), save_path)

    offset = energy_offset(eval_model, train_ds, device, batch_size = eval_batch_size)

    accelerator.print(f'\n{variant} 3BPA test results (meV / meV/A):')
    for split, filename in TEST_SPLITS:
        test_ds = to_kcal_dataset(*parse_xyz(data_path / filename), energy_ref_ev)
        e_rmse, e_mae, f_rmse, f_mae = evaluate(eval_model, test_ds, offset, device, batch_size = eval_batch_size)
        accelerator.print(f'{split:<10} | E RMSE {e_rmse:6.2f} (MAE {e_mae:6.2f}) | F RMSE {f_rmse:6.2f} (MAE {f_mae:6.2f})')

if __name__ == '__main__':
    fire.Fire(train)
