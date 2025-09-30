import os
import re
import glob
import warnings
import argparse
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# Person dataset (ConfLongDemo_JSI.txt) — matches the TF code
# ----------------------------
CLASS_MAP = {
    'lying down': 0,
    'lying': 0,
    'sitting down': 1,
    'sitting': 1,
    'standing up from lying': 2,
    'standing up from sitting': 2,
    'standing up from sitting on the ground': 2,
    "walking": 3,
    "falling": 4,
    'on all fours': 5,
    'sitting on the ground': 6,
}  # 11 → 7

SENSOR_IDS = {
    "010-000-024-033": 0,
    "010-000-030-096": 1,
    "020-000-033-111": 2,
    "020-000-032-221": 3,
}


def _load_person_series(path: str):
    """
    Parse data/person/ConfLongDemo_JSI.txt into per-person continuous series.

    Returns:
      all_x: list of np.ndarray, each [T_i, 7] (4 one-hot sensor + 3 floats)
      all_y: list of np.ndarray, each [T_i] of int labels in [0..6]
      all_feats, all_labels_onehot: stacked arrays for prints (not normalized)
    """
    all_x, all_y = [], []
    series_x, series_y = [], []
    all_feats = []
    all_labels = []

    current_person = None
    with open(path, "r") as f:
        for line in f:
            arr = line.split(",")
            if len(arr) < 8:
                # TF code breaks here; we do the same (end of file / malformed)
                break

            person_id = arr[0]
            if current_person is None:
                current_person = person_id

            if person_id != current_person:
                # enqueue & reset when person changes (match TF)
                if series_x:
                    all_x.append(np.stack(series_x, axis=0))
                    all_y.append(np.array(series_y, dtype=np.int32))
                series_x, series_y = [], []
                current_person = person_id

            sensor_id = SENSOR_IDS[arr[1]]
            label_col = CLASS_MAP[arr[7].replace("\n", "")]
            feat_2 = np.array(arr[4:7], dtype=np.float32)     # 3 floats
            feat_1 = np.zeros(4, dtype=np.float32)            # 4 one-hot
            feat_1[sensor_id] = 1.0
            feat = np.concatenate([feat_1, feat_2])           # [7]

            series_x.append(feat)
            series_y.append(label_col)
            all_feats.append(feat)
            onehot = np.zeros(7, dtype=np.float32)
            onehot[label_col] = 1.0
            all_labels.append(onehot)

    # push last person
    if series_x:
        all_x.append(np.stack(series_x, axis=0))
        all_y.append(np.array(series_y, dtype=np.int32))

    all_labels = np.stack(all_labels, axis=0)  # [N,7]
    prior = np.mean(all_labels, axis=0)
    all_feats = np.stack(all_feats, axis=0)    # [N,7]

    print("all_labels.shape:", str(all_labels.shape))
    print("Resampled Prior:", str(prior * 100))
    print("all_feats.shape:", str(all_feats.shape))

    # TF printed means/std (but did NOT apply normalization)
    all_mean = np.mean(all_feats, axis=0)
    all_std = np.std(all_feats, axis=0)
    all_mean[:4] = 0  # (one-hots)
    all_std[:4] = 1
    print("all_mean:", str(all_mean))
    print("all_std:", str(all_std))

    return all_x, all_y


def cut_in_sequences(all_x, all_y, seq_len: int, inc: int):
    """
    Match TF cut_in_sequences: returns arrays stacked as [T, N, D] and [T, N].
    """
    sequences_x = []
    sequences_y = []

    for x, y in zip(all_x, all_y):
        T = x.shape[0]
        if T <= seq_len:
            continue
        for s in range(0, T - seq_len + 1, inc):
            start = s
            end = start + seq_len
            sequences_x.append(x[start:end])       # [seq_len, D]
            sequences_y.append(y[start:end])       # [seq_len]

    if not sequences_x:
        raise ValueError("No sequences generated. Check seq_len/inc.")

    X = np.stack(sequences_x, axis=1)  # [T, N, D]
    Y = np.stack(sequences_y, axis=1)  # [T, N]
    return X, Y


class PersonSequenceDataset(Dataset):
    """
    Wrap pre-cut arrays [T, N, D] and [T, N] into per-sequence samples.
    Returns:
      x: [T, D] float32
      y: [T]    int64
    """
    def __init__(self, X_TND: np.ndarray, Y_TN: np.ndarray):
        assert X_TND.ndim == 3 and Y_TN.ndim == 2
        assert X_TND.shape[0] == Y_TN.shape[0]
        assert X_TND.shape[1] == Y_TN.shape[1]
        self.X = X_TND
        self.Y = Y_TN
        self.T, self.N, self.D = X_TND.shape

    def __len__(self):
        return self.N

    def __getitem__(self, idx: int):
        x = self.X[:, idx, :]    # [T, D]
        y = self.Y[:, idx]       # [T]
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.int64))


def _collate_time_major(batch, time_major: bool):
    xs, ys = zip(*batch)  # list of [T,D] and [T]
    x = torch.stack(xs, dim=1 if time_major else 0)  # [T,B,D] or [B,T,D]
    y = torch.stack(ys, dim=1 if time_major else 0)  # [T,B]   or [B,T]
    return x, y


def collate_time_major_true(batch):
    return _collate_time_major(batch, True)


def collate_time_major_false(batch):
    return _collate_time_major(batch, False)


def build_person_dataloaders(
    person_path: str = "data/person/ConfLongDemo_JSI.txt",
    seq_len: int = 32,
    inc: Optional[int] = None,   # if None → seq_len//2 (match TF)
    batch_size: int = 64,        # TF used 64 in fit()
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = True,
):
    all_x, all_y = _load_person_series(person_path)
    if inc is None or inc <= 0:
        inc = seq_len // 2
    X_TND, Y_TN = cut_in_sequences(all_x, all_y, seq_len=seq_len, inc=inc)

    num_classes = int(max(CLASS_MAP.values())) + 1

    # Split indices
    total_seqs = X_TND.shape[1]
    print(f"Total number of training sequences: {total_seqs}")
    rng = np.random.RandomState(27731)
    perm = rng.permutation(total_seqs)
    valid_size = int(0.1 * total_seqs)
    test_size = int(0.15 * total_seqs)

    valid_idx = perm[:valid_size]
    test_idx = perm[valid_size:valid_size + test_size]
    train_idx = perm[valid_size + test_size:]

    # Compute class weights using only the training portion
    train_labels = Y_TN[:, train_idx].reshape(-1)
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1.0)
    class_weights /= max(class_weights.mean(), 1e-6)

    train_ds = PersonSequenceDataset(X_TND[:, train_idx, :], Y_TN[:, train_idx])
    valid_ds = PersonSequenceDataset(X_TND[:, valid_idx, :], Y_TN[:, valid_idx])
    test_ds  = PersonSequenceDataset(X_TND[:, test_idx,  :], Y_TN[:, test_idx])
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
    feat_dim = X_TND.shape[2]
    return train_loader, valid_loader, test_loader, feat_dim, class_weights.astype(np.float32)


# ----------------------------
# Model (SpikeLTC or LSTM) + Linear head → 7 classes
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


class PersonLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,
        hidden_units: int,
        num_classes: int,
        lr: Optional[float] = None,
        time_major: bool = True,
        sparsity: float = 0.0,
        spike_cfg: Optional[Dict] = None,   # dict with SpikeLTC kwargs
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
        if lr is None:
            lr = 0.001

        self.save_hyperparameters()
        self.time_major = time_major
        self.num_classes = num_classes

        if class_weights is None:
            weight_tensor = torch.ones(num_classes, dtype=torch.float32)
        else:
            weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
            if weight_tensor.numel() != num_classes:
                raise ValueError(f"class_weights expected length {num_classes}, got {weight_tensor.numel()}")
        weight_tensor = weight_tensor / max(weight_tensor.mean().item(), 1e-6)
        self.register_buffer("class_weights", weight_tensor)

        mt = model_type.lower()
        if mt in ("spike_ltc", "ltc"):
            assert SpikeLTC is not None, "Please install `ncps` to use SpikeLTC."
            cfg = dict(
                return_sequences=True,
                batch_first=True,
                output_type="filtered",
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

        # Classification head like tf.layers.Dense(7)
        self.head = nn.Linear(core_out_dim, num_classes)
        self.lr = lr
        self._sparsity = float(sparsity)
        self._masks: Dict[str, torch.Tensor] = {}

        self._ltc_bounds = dict(w=(w_min_value, w_max_value), gleak=(gleak_min_value, gleak_max_value), cm=(cm_min_value, cm_max_value))
        self._ltc_inits = dict(w=(w_init_min, w_init_max), cm=(cm_init_min, cm_init_max), gleak=(gleak_init_min, gleak_init_max),
                               fix_cm=fix_cm, fix_gleak=fix_gleak, fix_vleak=fix_vleak)
        self._force_init_ltc_params()

    # ------- LTC init helpers -------
    def _maybe_get_cell(self):
        return getattr(self.core, "cell", None)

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
        for name in ("w_rec", "w_sens", "w", "sensory_w"):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, wmin, wmax)
        for name, lo, hi in (("cm", cmin, cmax), ("gleak", gmin, gmax)):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, lo, hi)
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
        Input:  [B, T, D]
        Output: logits [B, T, C]
        """
        out, _ = self.core(x) if not isinstance(self.core, nn.LSTM) else self.core(x)
        logits = self.head(out)
        return logits

    def _prep_batch(self, batch):
        x, y = batch  # x: [B,T,D] or [T,B,D]; y: [B,T] or [T,B]
        if self.time_major:
            x = x.transpose(0, 1)  # [B,T,D]
            y = y.transpose(0, 1)  # [B,T]
        return x, y

    def _loss_acc(self, logits: torch.Tensor, y: torch.Tensor):
        # logits: [B,T,C], y: [B,T]
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, C), y.reshape(B * T), weight=self.class_weights)
        pred = logits.argmax(dim=-1)  # [B,T]
        acc = (pred == y).float().mean()
        return loss, acc

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_acc(logits, y)
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=x.size(0))
        self.log("accuracy", acc, prog_bar=False, on_step=True, on_epoch=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_acc(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("val_accuracy", acc, prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def test_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_acc(logits, y)
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("test_accuracy", acc, prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def on_fit_start(self):
        # Sparsify (like TF mask), then clamp once initially.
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
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._masks:
                    p.mul_(self._masks[name])
        self._force_clamp_ltc_params()

from torch import no_grad
# ----------------------------
# Eval helpers (TF-like: CE loss & accuracy over all time steps)
# ----------------------------
@no_grad()
def evaluate_loader_classification(pl_module, loader, time_major: bool, device):
    was_training = pl_module.training
    original_device = next(pl_module.parameters()).device
    if original_device != device:
        pl_module.to(device)
    pl_module.eval()

    total_loss = 0.0
    total_frames = 0
    total_correct = 0

    weight = getattr(pl_module, "class_weights", None)
    criterion = nn.CrossEntropyLoss(weight=weight, reduction='sum')

    for batch in loader:
        x, y = batch
        if time_major:
            x = x.transpose(0, 1).contiguous()
            y = y.transpose(0, 1).contiguous()
        else:
            x = x.contiguous()
            y = y.contiguous()

        x = x.to(device)
        y = y.to(device).long()

        out = pl_module(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out  # [B,T,C]

        B, T, C = logits.shape
        loss = criterion(logits.reshape(B * T, C), y.reshape(B * T))
        total_loss += loss.item()
        total_frames += B * T

        preds = logits.argmax(dim=-1)
        total_correct += (preds == y).sum().item()

    if original_device != device:
        pl_module.to(original_device)
    if was_training:
        pl_module.train()

    avg_loss = total_loss / max(1, total_frames)
    accuracy = total_correct / max(1, total_frames)
    return avg_loss, accuracy


def _epoch_from_ckpt_path(path: str) -> int:
    base = os.path.basename(path)
    m = re.search(r"epoch\D*(\d+)", base)
    if m:
        try:
            return int(m.group(1))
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
    if not dirpath or not os.path.isdir(dirpath):
        return None
    best_path = None
    best_val = float("inf")
    for p in glob.glob(os.path.join(dirpath, "*.ckpt")):
        base = os.path.basename(p)
        if base.startswith("epoch=") and "-val_loss=" in base and base.endswith(".ckpt"):
            try:
                val_str = base.split("-val_loss=")[1].split(".ckpt")[0]
                v = float(val_str)
            except Exception:
                continue
            if v < best_val:
                best_val = v
                best_path = p
    return best_path


def get_best_ckpt_path(ckpt_cb: ModelCheckpoint) -> Tuple[Optional[str], Optional[str]]:
    if getattr(ckpt_cb, "best_model_path", ""):
        return ckpt_cb.best_model_path, "best"
    if getattr(ckpt_cb, "dirpath", ""):
        scanned = _scan_best_ckpt(ckpt_cb.dirpath)
        if scanned:
            return scanned, "scan"
    if getattr(ckpt_cb, "last_model_path", ""):
        return ckpt_cb.last_model_path, "last"
    return None, None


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
        train_loss, train_acc = evaluate_loader_classification(pl_module, self.train_loader, self.time_major, device)
        val_loss,   val_acc   = evaluate_loader_classification(pl_module, self.valid_loader, self.time_major, device)
        test_loss,  test_acc  = evaluate_loader_classification(pl_module, self.test_loader,  self.time_major, device)
        print(
            "Epochs {:03d}, train loss: {:0.2f}, train accuracy: {:0.2f}%, "
            "valid loss: {:0.2f}, valid accuracy: {:0.2f}%, "
            "test loss: {:0.2f}, test accuracy: {:0.2f}%".format(
                e, train_loss, train_acc * 100.0, val_loss, val_acc * 100.0, test_loss, test_acc * 100.0
            )
        )


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    # Data / I/O (match TF)
    parser.add_argument("--person_path", default="data/person/ConfLongDemo_JSI.txt")
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=32, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)  # TF used 64
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--inc", type=int, default=0, help="0/<=0 -> use seq_len//2 (TF parity)")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader yields [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0, help="force CPU to mimic TF script")

    # Logging cadence (validate/print every N epochs, like TF log_period)
    parser.add_argument("--log", type=int, default=10)

    # LR & sparsity
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sparsity", type=float, default=0.0)

    # SpikeLTC knobs (kept exactly)
    parser.add_argument("--output_type", default="filtered", choices=["filtered", "spikes", "voltage"])
    parser.add_argument("--ode_unfolds", type=int, default=6)
    parser.add_argument("--use_adaptation", type=int, default=1)
    parser.add_argument("--tau_syn", type=float, default=2.0)
    parser.add_argument("--tau_adapt", type=float, default=20.0)
    parser.add_argument("--tau_out", type=float, default=2.0)
    parser.add_argument("--surrogate_slope", type=float, default=5.0)

    # LTC-style init & clamp (names aligned)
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
    parser.add_argument("--ltc_cm_t_min", type=float, default=1e-6)   # mapped to cm
    parser.add_argument("--ltc_cm_t_max", type=float, default=1000)   # mapped to cm
    parser.add_argument("--fix_cm", type=str, default=None)
    parser.add_argument("--fix_gleak", type=str, default=None)
    parser.add_argument("--fix_vleak", type=str, default=None)

    args = parser.parse_args()

    # Data
    tm = bool(args.time_major)
    inc = None if args.inc <= 0 else args.inc
    train_loader, valid_loader, test_loader, feat_dim, class_weights = build_person_dataloaders(
        person_path=args.person_path,
        seq_len=args.seq_len,
        inc=inc,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )
    num_classes = class_weights.shape[0]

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

    model = PersonLightning(
        model_type=args.model,
        input_dim=feat_dim,             # 7 features
        hidden_units=args.size,
        num_classes=num_classes,        # 7 classes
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
        cm_min_value=args.ltc_cm_t_min,   # map cm_t_* -> cm_*
        cm_max_value=args.ltc_cm_t_max,
        fix_cm=_parse_optional_float(args.fix_cm),
        fix_gleak=_parse_optional_float(args.fix_gleak),
        fix_vleak=_parse_optional_float(args.fix_vleak),
    )

    # Checkpoints: best val_loss (like TF "save best")
    ckpt_dir = os.path.join("tf_sessions", "person", args.model)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_kwargs = dict(
        dirpath=ckpt_dir,
        filename="epoch={epoch:03d}-val_loss={val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    try:
        ckpt_cb = ModelCheckpoint(auto_insert_metric_name=False, **ckpt_kwargs)
    except TypeError:
        ckpt_cb = ModelCheckpoint(**ckpt_kwargs)

    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"person_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)

    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    if bool(args.cpu_only) or os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        accelerator = "cpu"
        devices = 1
    else:
        accelerator = "auto"
        devices = "auto"

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        log_every_n_steps=1,
        check_val_every_n_epoch=max(1, args.log),  # validate every log epochs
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
        try:
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        best_epoch = _epoch_from_ckpt_path(best_path)
    else:
        best_epoch = -1

    device = torch.device("cuda" if (accelerator != "cpu" and torch.cuda.is_available()) else "cpu")
    train_loss, train_acc = evaluate_loader_classification(model, train_loader, tm, device)
    val_loss,   val_acc   = evaluate_loader_classification(model, valid_loader, tm, device)
    test_loss,  test_acc  = evaluate_loader_classification(model, test_loader,  tm, device)

    epoch_label = f"{best_epoch:03d}" if best_epoch >= 0 else "N/A"
    print(
        f"Best epoch {epoch_label} [source: {source or 'none'}], "
        f"train loss: {train_loss:.2f}, train accuracy: {train_acc*100:.2f}%, "
        f"valid loss: {val_loss:.2f}, valid accuracy: {val_acc*100:.2f}%, "
        f"test loss: {test_loss:.2f}, test accuracy: {test_acc*100:.2f}%"
    )

    # CSV exactly like TF (no sparsity in filename; columns & order match)
    results_dir = os.path.join("results", "person")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train accuracy, valid loss, valid accuracy, test loss, test accuracy\n")
    with open(csv_path, "a") as f:
        f.write("{:03d}, {:0.2f}, {:0.2f}, {:0.2f}, {:0.2f}, {:0.2f}, {:0.2f}\n".format(
            best_epoch if best_epoch >= 0 else 0,
            train_loss, train_acc*100,
            val_loss,   val_acc*100,
            test_loss,  test_acc*100
        ))


if __name__ == "__main__":
    main()
