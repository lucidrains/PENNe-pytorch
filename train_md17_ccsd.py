# /// script
# dependencies = [
#   "PENNe-pytorch",
#   "accelerate",
#   "ema-pytorch",
#   "fire",
#   "numpy",
#   "tqdm"
# ]
# ///

from __future__ import annotations
import io
import math
from pathlib import Path
import urllib.request
import zipfile

import fire
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from accelerate import Accelerator
from ema_pytorch import EMA

import einx
from einops import repeat
from torch_einops_utils import tree_map_tensor_to_device

from PENNe_pytorch import PENNe, ExperimentalPENNe

# constants

BASE_URL = 'http://www.quantum-machine.org/gdml/data/npz/'

# sGDML coupled-cluster benchmarks (Chmiela et al., Nature Communications 2018)
# DFT baselines are exact same-geometry PBE+TS errors on the official test splits (kcal/mol, kcal/(mol*A))

BENCHMARKS = {
    'ethanol': ('ethanol_ccsd_t', 'CCSD(T)/cc-pVTZ', (0.974, 1.238, 5.138, 6.236)),
    'aspirin': ('aspirin_ccsd', 'CCSD/cc-pVDZ', (1.253, 1.551, 4.610, 6.465)),
    'malonaldehyde': ('malonaldehyde_ccsd_t', 'CCSD(T)/cc-pVDZ', None),
    'toluene': ('toluene_ccsd_t', 'CCSD(T)/cc-pVTZ', None),
    'benzene': ('benzene_ccsd_t', 'CCSD(T)/cc-pVTZ', None)
}

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

# data

def download_dataset(data_dir: Path, stem: str):
    zip_path = data_dir / f'{stem}.zip'
    if not zip_path.exists():
        data_dir.mkdir(parents = True, exist_ok = True)
        zip_path.write_bytes(urllib.request.urlopen(f'{BASE_URL}{stem}.zip', timeout = 60).read())
    return zip_path

def load_split(zip_path: Path, filename: str):
    with zipfile.ZipFile(zip_path) as zf:
        data = np.load(io.BytesIO(zf.read(filename)), allow_pickle = True)
        z = torch.tensor(data['z'].astype(np.int64), dtype = torch.long)
        coords = torch.tensor(data['R'], dtype = torch.float32)
        energies = torch.tensor(data['E'].reshape(-1), dtype = torch.float64)
        forces = torch.tensor(data['F'], dtype = torch.float32)

    species = repeat(z, 'n -> b n', b = len(coords)).clone()
    return species, coords, energies, forces

def to_dataset(species, coords, energies, forces, energy_ref):
    return TensorDataset(species, coords, (energies - energy_ref).float(), forces)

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
    e_err = pred_e + offset - dataset.tensors[2]
    f_err = pred_f - dataset.tensors[3]

    return (
        e_err.abs().mean().item(),
        e_err.square().mean().sqrt().item(),
        f_err.abs().mean().item(),
        f_err.square().mean().sqrt().item()
    )

# train

def train(
    molecule = 'ethanol',
    data_dir = './data/md17_ccsd',
    epochs = 150,
    batch_size = 16,
    eval_batch_size = 32,
    num_val = 50,
    lr = 3e-3,
    min_lr = 1e-4,
    warmup_epochs = 5,
    weight_decay = 1e-5,
    grad_clip = 1.0,
    energy_weight = 1.0,
    force_weight = 10.0,
    ema_decay = 0.99,
    dim = 64,
    cutoffs = (6.0, 6.0, 6.0, 4.0),
    scf_tol = 1e-4,
    polarizable = True,
    experimental = True,
    val_every = 5,
    stop_below_e_mae = None,
    stop_below_f_mae = None,
    seed = 42,
    cpu = False,
    save_path = None
):
    assert molecule in BENCHMARKS, f'unknown molecule {molecule}, choose from {tuple(BENCHMARKS)}'
    stem, theory, dft_baseline = BENCHMARKS[molecule]

    torch.manual_seed(seed)

    accelerator = Accelerator(cpu = cpu)
    device = accelerator.device

    data_path = Path(data_dir)
    if accelerator.is_main_process:
        download_dataset(data_path, stem)
    accelerator.wait_for_everyone()

    zip_path = data_path / f'{stem}.zip'

    # split official 1000-frame coupled-cluster train set (950 train / 50 val)

    train_all = load_split(zip_path, f'{stem}-train.npz')
    perm = torch.randperm(len(train_all[0]), generator = torch.Generator().manual_seed(seed))
    train_idx, val_idx = perm[num_val:], perm[:num_val]

    energy_ref = train_all[2][train_idx].mean().item()
    train_ds = to_dataset(*(t[train_idx] for t in train_all), energy_ref)
    val_ds = to_dataset(*(t[val_idx] for t in train_all), energy_ref)
    test_ds = to_dataset(*load_split(zip_path, f'{stem}-test.npz'), energy_ref)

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
    accelerator.print(
        f'training {variant} ({num_params:,} params) on {molecule} {theory} '
        f'({len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test) on {device}'
    )

    best_score, best_state = float('inf'), None
    pbar = tqdm(range(1, epochs + 1), disable = not accelerator.is_local_main_process)

    for epoch in pbar:
        model.train()
        e_mse = f_mse = 0.0

        for sp_b, coords_b, e_b, f_b in train_loader:
            optimizer.zero_grad()

            pred_e, pred_f = model(sp_b, coords_b, return_forces = True)
            e_loss = pairwise_energy_loss(pred_e, e_b)
            f_loss = F.mse_loss(pred_f, f_b)
            loss = energy_weight * e_loss + force_weight * f_loss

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
            e_mae, e_rmse, f_mae, f_rmse = evaluate(ema.ema_model, val_ds, offset, device, batch_size = eval_batch_size)
            score = e_mae + f_mae

            marker = ''
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in ema.ema_model.state_dict().items()}
                marker = ' *'

            pbar.write(
                f'epoch {epoch:3d}/{epochs} | val E MAE {e_mae:.4f} (RMSE {e_rmse:.4f}) kcal/mol | '
                f'val F MAE {f_mae:.4f} (RMSE {f_rmse:.4f}) kcal/(mol*A){marker}'
            )

            has_target = exists(stop_below_e_mae) or exists(stop_below_f_mae)
            e_ok = not exists(stop_below_e_mae) or e_mae < stop_below_e_mae
            f_ok = not exists(stop_below_f_mae) or f_mae < stop_below_f_mae

            if has_target and e_ok and f_ok:
                pbar.write(f'early stop at epoch {epoch}: passed DFT target (E MAE {e_mae:.4f}, F MAE {f_mae:.4f})')
                break

    if not accelerator.is_main_process:
        return

    # evaluate best EMA checkpoint on official held-out coupled-cluster test set

    eval_model = ema.ema_model
    if exists(best_state):
        eval_model.load_state_dict(best_state)

    if exists(save_path):
        torch.save(eval_model.state_dict(), save_path)

    offset = energy_offset(eval_model, train_ds, device, batch_size = eval_batch_size)
    e_mae, e_rmse, f_mae, f_rmse = evaluate(eval_model, test_ds, offset, device, batch_size = eval_batch_size)

    accelerator.print(f'\n{molecule} {theory} held-out test results (n={len(test_ds)}, kcal/mol & kcal/(mol*A)):')
    accelerator.print(f'{variant:<14} | E MAE {e_mae:.4f} (RMSE {e_rmse:.4f}) | F MAE {f_mae:.4f} (RMSE {f_rmse:.4f})')

    if exists(dft_baseline):
        be_mae, be_rmse, bf_mae, bf_rmse = dft_baseline
        accelerator.print(f'{"DFT (PBE+TS)":<14} | E MAE {be_mae:.4f} (RMSE {be_rmse:.4f}) | F MAE {bf_mae:.4f} (RMSE {bf_rmse:.4f})')
        accelerator.print(f'{"vs DFT":<14} | {be_mae / e_mae:.1f}x lower energy error | {bf_mae / f_mae:.1f}x lower force error')

if __name__ == '__main__':
    fire.Fire(train)
