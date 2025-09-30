# occupancy_pl.py
import os
import re
import glob
import warnings
import argparse
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import CSVLogger

# Optional: better GPU matmul perf on Ampere+
try:
    torch.set_float32_matmul_precision("medium")
except Exception:
    pass


# ----------------------------
# Data: Occupancy (classification)
# ----------------------------
COLS_X = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
COL_Y = "Occupancy"


def _read_occupancy_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    x = df[COLS_X].values.astype(np.float32)  # [N, 5]
    y = df[COL_Y].values.astype(np.int64)     # [N]
    return x, y


def _cut_xy_sequences(
    x: np.ndarray, y: np.ndarray, seq_len: int, inc: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    xs, ys = [], []
    n = x.shape[0]
    if n < seq_len:
        return xs, ys
    for s in range(0, n - seq_len + 1, inc):
        start = s
        end = start + seq_len
        xs.append(x[start:end])       # [T, D]
        ys.append(y[start:end])       # [T]
    return xs, ys


class OccupancySequenceDataset(Dataset):
    """
    Holds pre-cut pairs. Returns:
      x: [T, D] (float32), y: [T] (long)
    """
    def __init__(self, xs: List[np.ndarray], ys: List[np.ndarray]):
        assert len(xs) == len(ys) and len(xs) > 0, "empty or mismatched pairs"
        self.pairs = list(zip(xs, ys))
        self.feat_dim = xs[0].shape[-1]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        x_np, y_np = self.pairs[idx]
        x = torch.from_numpy(x_np.astype(np.float32))
        y = torch.from_numpy(y_np.astype(np.int64))
        return x, y


def _collate_time_major(batch: List[Tuple[torch.Tensor, torch.Tensor]], time_major: bool = True):
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)  # [B, T, D]
    y = torch.stack(ys, dim=0)  # [B, T]
    if time_major:
        x = x.transpose(0, 1)   # [T, B, D]
        y = y.transpose(0, 1)   # [T, B]
    return x, y


def collate_time_major_true(batch):
    return _collate_time_major(batch, True)


def collate_time_major_false(batch):
    return _collate_time_major(batch, False)


def build_occupancy_dataloaders(
    data_dir: str = "data/occupancy",
    seq_len: int = 16,
    train_inc: int = 1,
    test_inc: int = 8,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = True,
):
    """
    Matches the original TF script:
      - Read datatraining.txt, datatest.txt, datatest2.txt
      - Normalize X by train mean/std
      - Train: inc=1; Test: inc=8
      - Validation: 10% split from train sequences using fixed permutation seed 893429
    """
    train_path = os.path.join(data_dir, "datatraining.txt")
    test0_path = os.path.join(data_dir, "datatest.txt")
    test1_path = os.path.join(data_dir, "datatest2.txt")

    train_x, train_y = _read_occupancy_csv(train_path)
    test0_x, test0_y = _read_occupancy_csv(test0_path)
    test1_x, test1_y = _read_occupancy_csv(test1_path)

    # Normalize using train stats (per feature)
    mean_x = np.mean(train_x, axis=0, keepdims=True)
    std_x = np.std(train_x, axis=0, keepdims=True)
    std_x = np.where(std_x == 0, 1.0, std_x)

    train_x = (train_x - mean_x) / std_x
    test0_x = (test0_x - mean_x) / std_x
    test1_x = (test1_x - mean_x) / std_x

    # Class distribution (used for weighted loss to counter imbalance)
    class_counts = np.bincount(train_y.astype(np.int64), minlength=2)
    if class_counts.size == 0:
        raise ValueError("No class counts computed from training labels")
    class_weights = class_counts.sum() / np.maximum(class_counts.astype(np.float32), 1.0)
    class_weights /= class_weights.mean()

    # Cut into sequences (train inc=1, test inc=8)
    tr_xs, tr_ys = _cut_xy_sequences(train_x, train_y, seq_len, train_inc)
    te0_xs, te0_ys = _cut_xy_sequences(test0_x, test0_y, seq_len, test_inc)
    te1_xs, te1_ys = _cut_xy_sequences(test1_x, test1_y, seq_len, test_inc)

    if not tr_xs:
        raise ValueError("No training sequences generated; reduce seq_len or check data.")

    # Fixed permutation split: 10% valid
    total_seqs = len(tr_xs)
    print(f"Total number of training sequences: {total_seqs}")
    perm = np.random.RandomState(893429).permutation(total_seqs)
    valid_size = int(0.1 * total_seqs)
    print(f"Validation split: {valid_size}, training split: {total_seqs - valid_size}")

    valid_idx = perm[:valid_size]
    train_idx = perm[valid_size:]

    tr_xs_final = [tr_xs[i] for i in train_idx]
    tr_ys_final = [tr_ys[i] for i in train_idx]
    va_xs_final = [tr_xs[i] for i in valid_idx]
    va_ys_final = [tr_ys[i] for i in valid_idx]

    # Test = concat(test0, test1)
    te_xs = te0_xs + te1_xs
    te_ys = te0_ys + te1_ys
    print(f"Total number of test sequences: {len(te_xs)}")

    train_ds = OccupancySequenceDataset(tr_xs_final, tr_ys_final)
    valid_ds = OccupancySequenceDataset(va_xs_final, va_ys_final)
    test_ds  = OccupancySequenceDataset(te_xs, te_ys)

    collate_fn = collate_time_major_true if time_major else collate_time_major_false
    persistent = bool(num_workers)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )
    return train_loader, valid_loader, test_loader, train_ds.feat_dim, class_weights.astype(np.float32)


# ----------------------------
# Model (SpikeLTC or LSTM) + Linear head -> 2 classes
# ----------------------------
try:
    from ncps.torch import SpikeLTC  # spiking LTC (sequence wrapper)
except Exception:
    SpikeLTC = None
    print("[WARN] ncps.torch.SpikeLTC not found. Install `ncps` to use spiking LTC.")


def _parse_optional_float(x: Optional[str]):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("none", "null", "nan", ""):
        return None
    return float(x)


class OccupancyLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,
        hidden_units: int,
        num_classes: int,
        lr: Optional[float] = None,
        time_major: bool = True,
        sparsity: float = 0.0,
        spike_cfg: Optional[Dict] = None,   # kwargs for SpikeLTC
        class_weights: Optional[torch.Tensor] = None,
        # LTC-style init & clamp
        w_init_min: float = 0.01,
        w_init_max: float = 1.0,
        cm_init_min: float = 0.5,
        cm_init_max: float = 0.5,
        gleak_init_min: float = 1.0,
        gleak_init_max: float = 1.0,
        w_min_value: float = 1e-5,
        w_max_value: float = 1e3,
        gleak_min_value: float = 1e-5,
        gleak_max_value: float = 1e3,
        cm_min_value: float = 1e-6,
        cm_max_value: float = 1e3,
        fix_cm: Optional[float] = None,
        fix_gleak: Optional[float] = None,
        fix_vleak: Optional[float] = None,
    ):
        super().__init__()
        # Default lr aligned with the SpikeLTC toy setup unless overridden
        if lr is None:
            lr = 0.001

        self.save_hyperparameters()

        self.time_major = time_major

        if class_weights is None:
            weight_tensor = torch.ones(num_classes, dtype=torch.float32)
        else:
            weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
            if weight_tensor.numel() != num_classes:
                raise ValueError(f"class_weights expected length {num_classes}, got {weight_tensor.numel()}")
        weight_tensor = weight_tensor / weight_tensor.mean().clamp(min=1e-6)
        self.register_buffer("class_weights", weight_tensor)
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)

        mt = model_type.lower()
        if mt in ("spike_ltc", "ltc"):
            assert SpikeLTC is not None, "Please install `ncps` to use SpikeLTC."
            cfg = dict(
                return_sequences=True,
                batch_first=True,
                output_type="voltage",   # will be overwritten by spike_cfg if provided
                ode_unfolds=6,
                use_adaptation=True,
                tau_syn=2.0,
                tau_adapt=20.0,
                tau_out=2.0,
                surrogate_slope=5.0,
            )
            if spike_cfg:
                cfg.update(spike_cfg)
            self.core = SpikeLTC(input_size=input_dim, units=hidden_units, **cfg)
            core_out_dim = hidden_units
        elif mt == "lstm":
            self.core = nn.LSTM(input_dim, hidden_units, num_layers=1, batch_first=True)
            core_out_dim = hidden_units
        else:
            raise ValueError(f"Unknown model_type={model_type}")

        # Classification head: 2 classes (like tf.layers.Dense(2))
        self.head = nn.Linear(core_out_dim, num_classes)
        self.lr = lr
        self._sparsity = float(sparsity)
        self._masks: Dict[str, torch.Tensor] = {}

        # Bounds / init ranges aligned to LTC/SpikeLTC cells
        self._ltc_bounds = dict(
            w=(w_min_value, w_max_value),
            gleak=(gleak_min_value, gleak_max_value),
            cm=(cm_min_value, cm_max_value),
        )
        self._ltc_inits = dict(
            w=(w_init_min, w_init_max),
            cm=(cm_init_min, cm_init_max),
            gleak=(gleak_init_min, gleak_init_max),
            fix_cm=fix_cm,
            fix_gleak=fix_gleak,
            fix_vleak=fix_vleak,
        )

        self._force_init_ltc_params()

    # ------- LTC init helpers -------
    def _maybe_get_cell(self):
        return getattr(self.core, "cell", None)  # SpikeLTC exposes underlying cell

    @torch.no_grad()
    def _uniform_fill_(self, p: torch.nn.Parameter, lo: float, hi: float):
        if abs(hi - lo) < 1e-12:
            p.data.fill_(lo)
        else:
            p.data.uniform_(lo, hi)

    @torch.no_grad()
    def _force_init_ltc_params(self):
        cell = self._maybe_get_cell()
        if cell is None:
            return

        wmin, wmax = self._ltc_inits["w"]
        cmin, cmax = self._ltc_inits["cm"]
        gmin, gmax = self._ltc_inits["gleak"]

        # ---- weights ----
        for name in ("w_rec", "w_sens", "w", "sensory_w"):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, wmin, wmax)

        # ---- cm / gleak ----
        for name, lo, hi in (("cm", cmin, cmax), ("gleak", gmin, gmax)):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, lo, hi)

        # ---- fix constants if requested ----
        if self._ltc_inits["fix_vleak"] is not None:
            p = getattr(cell, "vleak", None)
            if isinstance(p, torch.nn.Parameter):
                p.data.fill_(float(self._ltc_inits["fix_vleak"]))
                p.requires_grad_(False)

        if self._ltc_inits["fix_cm"] is not None:
            p = getattr(cell, "cm", None)
            if isinstance(p, torch.nn.Parameter):
                p.data.fill_(float(self._ltc_inits["fix_cm"]))
                p.requires_grad_(False)

        if self._ltc_inits["fix_gleak"] is not None:
            p = getattr(cell, "gleak", None)
            if isinstance(p, torch.nn.Parameter):
                p.data.fill_(float(self._ltc_inits["fix_gleak"]))
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Always expects [B, T, D] and returns logits [B, T, C].
        """
        if isinstance(self.core, nn.LSTM):
            out, _ = self.core(x)      # [B, T, H]
        else:
            out, _ = self.core(x)      # [B, T, H]
        logits = self.head(out)        # [B, T, C]
        return logits

    def _prep_batch(self, batch):
        x, y = batch  # x: [T,B,D] or [B,T,D]; y: [T,B] or [B,T]
        if self.time_major:            # convert to [B,T,D] / [B,T]
            x = x.transpose(0, 1)
            y = y.transpose(0, 1)
        return x, y

    @staticmethod
    def _flatten_logits_targets(logits: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # logits: [B, T, C] -> [B*T, C]; y: [B, T] -> [B*T]
        B, T, C = logits.shape
        return logits.reshape(B * T, C), y.reshape(B * T)

    def _accuracy(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = torch.argmax(logits, dim=-1)  # [B, T]
        correct = (pred == y).float().mean()
        return correct

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)                           # [B, T, C]
        logits_f, y_f = self._flatten_logits_targets(logits, y)
        loss = self.criterion(logits_f, y_f)
        acc = self._accuracy(logits, y)

        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("accuracy", acc, prog_bar=False, on_step=True, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        logits_f, y_f = self._flatten_logits_targets(logits, y)
        loss = self.criterion(logits_f, y_f)
        acc = self._accuracy(logits, y)

        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("val_accuracy", acc, prog_bar=False, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def test_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        logits_f, y_f = self._flatten_logits_targets(logits, y)
        loss = self.criterion(logits_f, y_f)
        acc = self._accuracy(logits, y)

        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("test_accuracy", acc, prog_bar=False, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def on_fit_start(self):
        # Apply sparsity masks once at start (like TF)
        if self._sparsity > 0:
            rng = torch.Generator(device=self.device)
            for name, p in self.named_parameters():
                if (p.ndim >= 2) and ("bias" not in name):
                    mask = (torch.rand_like(p, generator=rng) > self._sparsity).float()
                    self._masks[name] = mask.to(self.device)
                    with torch.no_grad():
                        p.mul_(self._masks[name])
                    self.print(f"[sparsity] Apply mask on {name} with level {self._sparsity:.2f}")
        self._force_clamp_ltc_params()

    @torch.no_grad()
    def _force_clamp_ltc_params(self):
        cell = self._maybe_get_cell()
        if cell is None:
            return
        wmin, wmax = self._ltc_bounds["w"]
        gmin, gmax = self._ltc_bounds["gleak"]
        cmin, cmax = self._ltc_bounds["cm"]

        for name in ("w_rec", "w_sens", "w", "sensory_w"):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                p.data.clamp_(wmin, wmax)

        p = getattr(cell, "gleak", None)
        if isinstance(p, torch.nn.Parameter):
            p.data.clamp_(gmin, gmax)
        p = getattr(cell, "cm", None)
        if isinstance(p, torch.nn.Parameter):
            p.data.clamp_(cmin, cmax)

    def on_after_backward(self):
        # Maintain sparsity and clamps each step
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._masks:
                    p.mul_(self._masks[name])
        self._force_clamp_ltc_params()


# ----------------------------
# Eval helpers (TF-like: mean loss & accuracy over all tokens)
# ----------------------------
@torch.no_grad()
def evaluate_loader_cls(
    model: nn.Module,
    dataloader: DataLoader,
    time_major: bool,
    device: torch.device,
) -> Tuple[float, float]:
    # Lưu trạng thái hiện tại rồi chuyển sang eval
    was_training = model.training
    model.to(device)
    model.eval()

    ce_sum = 0.0
    n_tokens = 0
    correct = 0
    weight = getattr(model, "class_weights", None)
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        if time_major:
            x = x.transpose(0, 1)  # [B,T,D]
            y = y.transpose(0, 1)  # [B,T]
        logits = model(x)                    # [B,T,C]
        B, T, C = logits.shape
        logits_f = logits.reshape(B * T, C)
        y_f = y.reshape(B * T)

        ce = nn.functional.cross_entropy(logits_f, y_f, reduction="sum", weight=weight)
        ce_sum += ce.item()
        n_tokens += (B * T)

        pred = logits.argmax(dim=-1)  # [B,T]
        correct += (pred == y).sum().item()

    # Khôi phục trạng thái ban đầu
    if was_training:
        model.train()

    mean_loss = ce_sum / max(1, n_tokens)
    acc = correct / max(1, n_tokens)
    return mean_loss, acc


def _epoch_from_ckpt_path(path: str) -> int:
    base = os.path.basename(path)
    match = re.search(r"epoch\D*(\d+)", base)
    if match:
        try:
            return int(match.group(1))
        except Exception:
            pass
    for part in base.split("-"):
        if part.startswith("epoch="):
            pieces = part.split("=")
            if pieces:
                try:
                    return int(pieces[-1])
                except Exception:
                    continue
    return -1


def _scan_best_ckpt(dirpath: str) -> Optional[str]:
    """
    Scan dirpath for files 'epoch=XXX-val_accuracy=YYY.ckpt' and return the one with max YYY.
    """
    if not dirpath or not os.path.isdir(dirpath):
        return None
    best_path = None
    best_val = -float("inf")
    for p in glob.glob(os.path.join(dirpath, "*.ckpt")):
        base = os.path.basename(p)
        if base.startswith("epoch=") and "-val_accuracy=" in base and base.endswith(".ckpt"):
            try:
                val_str = base.split("-val_accuracy=")[1].split(".ckpt")[0]
                v = float(val_str)
            except Exception:
                continue
            if v > best_val:
                best_val = v
                best_path = p
    return best_path


def get_best_ckpt_path(ckpt_cb: ModelCheckpoint) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (path, source) where source in {"best","scan","last",None}
    """
    if getattr(ckpt_cb, "best_model_path", ""):
        return ckpt_cb.best_model_path, "best"
    if getattr(ckpt_cb, "dirpath", ""):
        scanned = _scan_best_ckpt(ckpt_cb.dirpath)
        if scanned:
            return scanned, "scan"
    if getattr(ckpt_cb, "last_model_path", ""):
        return ckpt_cb.last_model_path, "last"
    return None, None


def load_best_weights_into(model: pl.LightningModule, ckpt_path: str, map_location="cpu"):
    try:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=map_location)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        print("[WARN] Ignored unexpected keys:", unexpected)
    if missing:
        print("[WARN] Missing keys (left as init):", missing)
    return model


# ----------------------------
# Periodic print callback (TF-like log cadence)
# ----------------------------
class PeriodicEvalPrinter(Callback):
    def __init__(self, train_loader, valid_loader, test_loader, time_major: bool, period: int = 50):
        super().__init__()
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.time_major = time_major
        self.period = max(1, int(period))

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        e = trainer.current_epoch
        if e % self.period != 0:
            return
        device = pl_module.device
        # Đánh giá ở eval() (hàm evaluate đã tự khôi phục), rồi đảm bảo quay lại train mode
        train_loss, train_acc = evaluate_loader_cls(pl_module, self.train_loader, self.time_major, device)
        val_loss,   val_acc   = evaluate_loader_cls(pl_module, self.valid_loader, self.time_major, device)
        test_loss,  test_acc  = evaluate_loader_cls(pl_module, self.test_loader,  self.time_major, device)
        print(
            "Epochs {:03d}, train loss: {:0.2f}, train accuracy: {:0.2f}%, "
            "valid loss: {:0.2f}, valid accuracy: {:0.2f}%, "
            "test loss: {:0.2f}, test accuracy: {:0.2f}%".format(
                e, train_loss, 100.0 * train_acc, val_loss, 100.0 * val_acc, test_loss, 100.0 * test_acc
            )
        )
        # Bảo đảm chắc chắn mode train cho epoch tiếp theo
        pl_module.train()


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    # Data / I/O
    parser.add_argument("--data_dir", default="data/occupancy")
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=32, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--train_inc", type=int, default=1)
    parser.add_argument("--test_inc", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader returns [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0, help="force CPU like the TF script")

    # Logging cadence (validate/print every N epochs, like TF log_period)
    parser.add_argument("--log", type=int, default=10)

    # LR & sparsity (no schedulers by default to match TF)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sparsity", type=float, default=0.0)

    # ---- Keep your SpikeLTC args (unchanged) ----
    parser.add_argument("--output_type", default="filtered", choices=["filtered", "spikes", "voltage"])
    parser.add_argument("--ode_unfolds", type=int, default=6)
    parser.add_argument("--use_adaptation", type=int, default=1)
    parser.add_argument("--tau_syn", type=float, default=2.0)
    parser.add_argument("--tau_adapt", type=float, default=20.0)
    parser.add_argument("--tau_out", type=float, default=2.0)
    parser.add_argument("--surrogate_slope", type=float, default=5.0)

    # LTC-style init & clamp
    parser.add_argument("--ltc_w_init_min", type=float, default=0.01)
    parser.add_argument("--ltc_w_init_max", type=float, default=1.0)
    parser.add_argument("--ltc_cm_init_min", type=float, default=0.5)
    parser.add_argument("--ltc_cm_init_max", type=float, default=0.5)
    parser.add_argument("--ltc_gleak_init_min", type=float, default=1.0)
    parser.add_argument("--ltc_gleak_init_max", type=float, default=1.0)
    parser.add_argument("--ltc_w_min", type=float, default=1e-5)
    parser.add_argument("--ltc_w_max", type=float, default=1000)
    parser.add_argument("--ltc_gleak_min", type=float, default=1e-5)
    parser.add_argument("--ltc_gleak_max", type=float, default=1000)
    parser.add_argument("--ltc_cm_t_min", type=float, default=1e-6)   # map -> cm
    parser.add_argument("--ltc_cm_t_max", type=float, default=1000)   # map -> cm
    parser.add_argument("--fix_cm", type=str, default=None)     # e.g. "0.5" or "None"
    parser.add_argument("--fix_gleak", type=str, default=None)  # e.g. "1.0" or "None"
    parser.add_argument("--fix_vleak", type=str, default=None)  # e.g. "0.0" or "None"

    args = parser.parse_args()

    # Data
    tm = bool(args.time_major)
    train_loader, valid_loader, test_loader, feat_dim, class_weights = build_occupancy_dataloaders(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        train_inc=args.train_inc,
        test_inc=args.test_inc,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )

    # SpikeLTC config (kept)
    spike_cfg = dict(
        output_type=args.output_type,
        ode_unfolds=args.ode_unfolds,
        use_adaptation=bool(args.use_adaptation),
        tau_syn=args.tau_syn,
        tau_adapt=args.tau_adapt,
        tau_out=args.tau_out,
        surrogate_slope=args.surrogate_slope,
    )

    model = OccupancyLightning(
        model_type=args.model,
        input_dim=feat_dim,
        hidden_units=args.size,
        num_classes=2,
        lr=args.lr,
        time_major=tm,
        sparsity=args.sparsity,
        spike_cfg=spike_cfg if args.model == "spike_ltc" else None,
        class_weights=class_weights,
        # LTC init/clamp
        w_init_min=args.ltc_w_init_min,
        w_init_max=args.ltc_w_init_max,
        cm_init_min=args.ltc_cm_init_min,
        cm_init_max=args.ltc_cm_init_max,
        gleak_init_min=args.ltc_gleak_init_min,
        gleak_init_max=args.ltc_gleak_init_max,
        w_min_value=args.ltc_w_min,
        w_max_value=args.ltc_w_max,
        gleak_min_value=args.ltc_gleak_min,
        gleak_max_value=args.ltc_gleak_max,
        cm_min_value=args.ltc_cm_t_min,
        cm_max_value=args.ltc_cm_t_max,
        fix_cm=_parse_optional_float(args.fix_cm),
        fix_gleak=_parse_optional_float(args.fix_gleak),
        fix_vleak=_parse_optional_float(args.fix_vleak),
    )

    # Checkpoints: best by validation accuracy (like TF best_valid_accuracy)
    ckpt_dir = os.path.join("tf_sessions", "occupancy", args.model)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_kwargs = dict(
        dirpath=ckpt_dir,
        filename="epoch={epoch:03d}-val_accuracy={val_accuracy:.6f}",
        monitor="val_accuracy",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    try:
        ckpt_cb = ModelCheckpoint(auto_insert_metric_name=False, **ckpt_kwargs)
    except TypeError:
        ckpt_cb = ModelCheckpoint(**ckpt_kwargs)

    # CSV logger (match project structure)
    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"occupancy_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)

    # Periodic TF-like console prints
    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    # Device selection (CPU if requested)
    if bool(args.cpu_only) or os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        accelerator = "cpu"
        devices = 1
    else:
        accelerator = "auto"
        devices = "auto"

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        log_every_n_steps=1,
        check_val_every_n_epoch=max(1, args.log),
        callbacks=[ckpt_cb, tf_like_cb],
        enable_progress_bar=True,
        deterministic=False,
        enable_model_summary=False,
        accelerator=accelerator,
        devices=devices,
        logger=logger,
    )

    # Train
    trainer.fit(model, train_loader, valid_loader)

    # Evaluate best (restore best like TF .restore())
    best_path, source = get_best_ckpt_path(ckpt_cb)
    if best_path:
        load_best_weights_into(model, best_path, map_location="cpu")
        best_epoch = _epoch_from_ckpt_path(best_path)
    else:
        best_epoch = -1

    device = torch.device("cuda" if (accelerator != "cpu" and torch.cuda.is_available()) else "cpu")
    train_loss, train_acc = evaluate_loader_cls(model, train_loader, tm, device)
    val_loss,   val_acc   = evaluate_loader_cls(model, valid_loader, tm, device)
    test_loss,  test_acc  = evaluate_loader_cls(model, test_loader,  tm, device)

    epoch_label = f"{best_epoch:03d}" if best_epoch >= 0 else "N/A"
    print(
        f"Best epoch {epoch_label} "
        f"[source: {source or 'none'}], "
        f"train loss: {train_loss:.2f}, train accuracy: {train_acc*100:.2f}%, "
        f"valid loss: {val_loss:.2f}, valid accuracy: {val_acc*100:.2f}%, "
        f"test loss: {test_loss:.2f}, test accuracy: {test_acc*100:.2f}%"
    )

    # CSV like TF (same columns / directory)
    results_dir = os.path.join("results", "occupancy")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}_{int(100*args.sparsity):02d}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train accuracy, valid loss, valid accuracy, test loss, test accuracy\n")
    with open(csv_path, "a") as f:
        f.write(f"{max(best_epoch, -1):03d}, {train_loss:.2f}, {train_acc*100:.2f}, "
                f"{val_loss:.2f}, {val_acc*100:.2f}, {test_loss:.2f}, {test_acc*100:.2f}\n")


if __name__ == "__main__":
    main()
