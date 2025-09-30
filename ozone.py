# ozone_pl.py
import os
import re
import glob
import argparse
import warnings
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

import numpy as np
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
# Grad-norm helper (mirrors your toy script)
# ----------------------------
def compute_step_grad_norms(model: nn.Module) -> Dict[str, float]:
    """
    Return dict: clean_param_name -> grad_norm (float). 0.0 if grad is None.
    Strips common prefixes like 'core.' and (especially) the nested '...cell.' part.
    """
    norms = {}
    for name, p in model.named_parameters():
        nm = name
        # Make names compact and consistent with your toy printout
        if "cell." in nm:
            nm = nm.split("cell.", 1)[1]  # keep after 'cell.'
        elif nm.startswith("core."):
            nm = nm[len("core."):]
        norms[nm] = 0.0 if (p.grad is None) else p.grad.norm().item()
    return norms


# ----------------------------
# Data: load ozone/eighthr.data → normalize → cut sequences
# ----------------------------
def _to_float(v: str) -> float:
    return 0.0 if v == "?" else float(v)

def load_ozone_rows(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads data/ozone/eighthr.data like the TF code:
      - keep rows even if they contain '?', counting them only (not dropping)
      - convert '?' -> 0.0
      - take features columns [1..-1) (72 feats), label = int(float(last))
      - global mean/std normalize features
    """
    x_list, y_list = [], []
    fname = os.path.join(data_path, "ozone", "eighthr.data")
    if not os.path.isfile(fname):
        raise FileNotFoundError(f"Cannot find file: {fname}")

    miss, total = 0, 0
    with open(fname, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split(",")
            total += 1

            # In TF code, they only *count* a line with '?' once then continue; they don't skip it.
            for i in range(1, len(parts) - 1):
                if parts[i] == "?":
                    miss += 1
                    break

            if len(parts) != 74:
                # TF breaks the loop if malformed length appears.
                break

            label = int(float(parts[-1]))
            feats = [_to_float(parts[i]) for i in range(1, len(parts) - 1)]  # 72-d
            x_list.append(np.asarray(feats, dtype=np.float32))
            y_list.append(int(label))

    print(f"Missing features in {miss} out of {total} samples ({100.0*miss/total:.2f})")
    print(f"Read {len(x_list)} lines")

    X = np.stack(x_list, axis=0).astype(np.float32)   # [N,72]
    y = np.asarray(y_list, dtype=np.int64)            # [N]
    print(f"Imbalance: {100*np.mean(y):.2f}%")

    # Normalize (global)
    X = (X - X.mean()) / (X.std() + 1e-8)
    return X, y

def cut_in_sequences_xy(x: np.ndarray, y: np.ndarray, seq_len: int, inc: int = 4) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    TF logic: for s in [0..N-seq_len) step inc:
       X_seq = x[s:s+seq_len]        -> [T,72]
       y_seq = y[s:s+seq_len]        -> [T]
    """
    xs, ys = [], []
    n = x.shape[0]
    if n < seq_len:
        return xs, ys
    for s in range(0, n - seq_len + 1, inc):
        xs.append(x[s:s+seq_len])
        ys.append(y[s:s+seq_len])
    return xs, ys

class OzoneSequenceDataset(Dataset):
    """
    Stores (X_seq[T,72], y_seq[T]) pairs in RAM.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 32, inc: int = 4):
        self.seq_len = int(seq_len)
        self.inc = int(inc)
        self.pairs: List[Tuple[np.ndarray, np.ndarray]] = []

        xs, ys = cut_in_sequences_xy(X, y, self.seq_len, self.inc)
        if not xs:
            raise ValueError("No sequences generated — check seq_len/inc.")
        self.pairs.extend(zip(xs, ys))
        self.feat_dim = X.shape[1]
        print(f"[Dataset] pairs={len(self.pairs)}, feat_dim={self.feat_dim}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_np, y_np = self.pairs[idx]  # [T,72], [T]
        x = torch.from_numpy(x_np.astype(np.float32))
        y = torch.from_numpy(y_np.astype(np.int64))
        return x, y

def ozone_splits(
    data_dir: str = "data",
    seq_len: int = 32,
    inc: int = 4,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = True,
):
    """
    Reproduces TF splitting:
      - build all sequences
      - shuffle with fixed seed (23489)
      - valid: first 10%, test: next 15%, train: remaining
    """
    X, y = load_ozone_rows(data_dir)
    ds_all = OzoneSequenceDataset(X, y, seq_len=seq_len, inc=inc)

    # Shuffle indices with TF's seed
    N = len(ds_all)
    perm = np.random.RandomState(23489).permutation(N)
    v_sz = int(0.10 * N)
    t_sz = int(0.15 * N)

    idx_valid = perm[:v_sz]
    idx_test  = perm[v_sz:v_sz + t_sz]
    idx_train = perm[v_sz + t_sz:]

    def _subset_dataset(base: OzoneSequenceDataset, indices: np.ndarray):
        # simple wrapper view
        class _View(Dataset):
            def __init__(self, parent, idxs):
                self.parent = parent
                self.idxs = idxs
                self.feat_dim = parent.feat_dim
            def __len__(self):
                return len(self.idxs)
            def __getitem__(self, i):
                return self.parent[self.idxs[i]]
        return _View(base, indices)

    ds_train = _subset_dataset(ds_all, idx_train)
    ds_valid = _subset_dataset(ds_all, idx_valid)
    ds_test  = _subset_dataset(ds_all, idx_test)

    def _collate(batch, tm=time_major):
        xs, ys = zip(*batch)             # list of [T,72], [T]
        x = torch.stack(xs, dim=0)       # [B,T,72]
        y = torch.stack(ys, dim=0)       # [B,T]
        if tm:
            x = x.transpose(0, 1)        # [T,B,72]
            y = y.transpose(0, 1)        # [T,B]
        return x, y

    persistent = bool(num_workers)

    train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=_collate, persistent_workers=persistent
    )
    valid_loader = DataLoader(
        ds_valid, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=_collate, persistent_workers=persistent
    )
    test_loader = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=_collate, persistent_workers=persistent
    )
    print(f"Total number of training sequences: {len(ds_train)}")
    return train_loader, valid_loader, test_loader, ds_all.feat_dim


# ----------------------------
# Model (SpikeLTC or LSTM) + Linear head -> 2 logits per timestep
# ----------------------------
try:
    from ncps.torch import SpikeLTC  # optional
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

class OzoneLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,
        hidden_units: int,
        lr: Optional[float] = None,
        time_major: bool = True,
        sparsity: float = 0.0,
        spike_cfg: Optional[Dict] = None,
        # LTC init/clamp ranges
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
            lr = 0.001 if model_type.lower() in ("ltc", "spike_ltc") else 0.001
        self.save_hyperparameters()
        self.time_major = time_major

        # ---- grad-norm accumulators (epoch scope) ----
        self._grad_norm_sums: Dict[str, float] = defaultdict(float)
        self._grad_norm_counts: Dict[str, int] = defaultdict(int)
        self._epoch_loss_sum: float = 0.0
        self._epoch_step_count: int = 0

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

        self.head = nn.Linear(core_out_dim, 2)  # binary logits
        # class weights: 0 -> 0.1, 1 -> 1.6  (matches target*1.5 + 0.1)
        self.register_buffer("ce_weights", torch.tensor([0.1, 1.6], dtype=torch.float32))
        self.criterion = nn.CrossEntropyLoss(weight=self.ce_weights)

        self.lr = float(lr)
        self._sparsity = float(sparsity)
        self._masks: Dict[str, torch.Tensor] = {}

        # LTC param bookkeeping
        self._ltc_bounds = dict(w=(w_min_value, w_max_value), gleak=(gleak_min_value, gleak_max_value), cm=(cm_min_value, cm_max_value))
        self._ltc_inits  = dict(w=(w_init_min, w_init_max), cm=(cm_init_min, cm_init_max), gleak=(gleak_init_min, gleak_init_max),
                                fix_cm=fix_cm, fix_gleak=fix_gleak, fix_vleak=fix_vleak)
        self._force_init_ltc_params()

    # ------- LTC helpers -------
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
                p.data.fill_(float(self._ltc_inits["fix_vleak"])); p.requires_grad_(False)
        if self._ltc_inits["fix_cm"] is not None:
            p = getattr(cell, "cm", None)
            if isinstance(p, torch.nn.Parameter):
                p.data.fill_(float(self._ltc_inits["fix_cm"])); p.requires_grad_(False)
        if self._ltc_inits["fix_gleak"] is not None:
            p = getattr(cell, "gleak", None)
            if isinstance(p, torch.nn.Parameter):
                p.data.fill_(float(self._ltc_inits["fix_gleak"])); p.requires_grad_(False)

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

    # ------- forward & steps -------
    def _prep_batch(self, batch):
        x, y = batch  # x:[T,B,72] or [B,T,72]; y:[T,B] or [B,T]
        if self.time_major:
            x = x.transpose(0, 1)  # -> [B,T,72]
            y = y.transpose(0, 1)  # -> [B,T]
        return x, y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,72]; returns logits [B,T,2]
        if isinstance(self.core, nn.LSTM):
            out, _ = self.core(x)
        else:
            out, _ = self.core(x)
        logits = self.head(out)
        return logits

    def _loss_and_f1(self, logits: torch.Tensor, y: torch.Tensor):
        # logits [B,T,2], y [B,T] int64
        B, T, C = logits.shape
        loss = self.criterion(logits.reshape(B*T, C), y.reshape(B*T))
        pred = logits.argmax(dim=-1).to(y.dtype)  # [B,T]
        lab = y
        # precision/recall over all elements (match TF)
        tp = (lab * pred).sum().float()
        tn = ((1 - lab) * (1 - pred)).sum().float()
        fp = ((1 - lab) * pred).sum().float()
        fn = (lab * (1 - pred)).sum().float()
        prec = tp / (tp + fp + 1e-5)
        rec  = tp / (tp + fn + 1e-5)
        f1 = 2 * (prec * rec) / (prec + rec + 1e-6)
        return loss, f1, prec, rec

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, f1, prec, rec = self._loss_and_f1(logits, y)

        # --- accumulate for epoch-avg loss printout (like your toy script) ---
        # NOTE: .item() is fine here for logging; Lightning still uses the returned Tensor for backprop.
        self._epoch_loss_sum += float(loss.item())
        self._epoch_step_count += 1

        # log like TF (loss + "accuracy"=F1)
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=x.size(0))
        self.log("acc",  f1,  prog_bar=False, on_step=True, on_epoch=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, f1, prec, rec = self._loss_and_f1(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("val_acc",  f1,  prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        # print TF-like precision/recall occasionally via callback below
        return {"val_loss": loss, "val_acc": f1, "val_prec": prec, "val_rec": rec}

    def test_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, f1, prec, rec = self._loss_and_f1(logits, y)
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("test_acc",  f1,  prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        return {"test_loss": loss, "test_acc": f1}

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    # --- Epoch lifecycle hooks for grad-norm printing ---
    def on_train_epoch_start(self):
        # Reset accumulators each epoch
        self._grad_norm_sums.clear()
        self._grad_norm_counts.clear()
        self._epoch_loss_sum = 0.0
        self._epoch_step_count = 0

    def on_after_backward(self):
        # Record per-step gradient norms (before any optimizer step)
        step_norms = compute_step_grad_norms(self)
        for name, g in step_norms.items():
            self._grad_norm_sums[name] += float(g)
            self._grad_norm_counts[name] += 1

        # Re-apply sparsity masks & clamp each step (original behavior)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._masks:
                    p.mul_(self._masks[name])
        self._force_clamp_ltc_params()

    def on_train_epoch_end(self):
        # Print epoch-avg loss and epoch-avg grad norms (toy-script style)
        avg_loss = (self._epoch_loss_sum / max(1, self._epoch_step_count))
        epoch_idx = int(self.current_epoch) + 1
        max_epochs = int(self.trainer.max_epochs) if self.trainer and self.trainer.max_epochs else epoch_idx
        print(f"\nEpoch {epoch_idx}/{max_epochs} - avg_loss: {avg_loss:.6f}")
        print("Gradient check (epoch-avg grad norms):")
        # print in a stable order based on parameter order
        seen = set()
        for name, _ in self.named_parameters():
            # apply same compact naming for consistency
            nm = name
            if "cell." in nm:
                nm = nm.split("cell.", 1)[1]
            elif nm.startswith("core."):
                nm = nm[len("core."):]
            if nm in seen:
                continue
            seen.add(nm)
            if self._grad_norm_counts.get(nm, 0) > 0:
                avg_g = self._grad_norm_sums[nm] / self._grad_norm_counts[nm]
                print(f"{nm}: grad_norm = {avg_g:.6f}")
            else:
                print(f"{nm}: NO GRADIENT")
        print("----")

    def on_fit_start(self):
        # Sparsify then clamp once initially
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


# ----------------------------
# Eval helpers (F1 named "accuracy" to match TF print)
# ----------------------------
@torch.no_grad()
def evaluate_loader_full(model: pl.LightningModule, dataloader: DataLoader, time_major: bool, device: torch.device):
    # --- save & switch mode ---
    was_training = model.training
    model.eval().to(device)

    total_loss = 0.0
    tp = tn = fp = fn = 0.0
    n_batches = 0
    ce = nn.CrossEntropyLoss(weight=model.ce_weights)
    for x, y in dataloader:
        if time_major:
            x = x.transpose(0, 1)  # [B,T,72]
            y = y.transpose(0, 1)  # [B,T]
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        B, T, C = logits.shape
        loss = ce(logits.reshape(B*T, C), y.reshape(B*T))
        total_loss += float(loss.item())
        pred = logits.argmax(dim=-1).to(y.dtype)
        lab = y
        tp += float((lab * pred).sum().item())
        tn += float(((1 - lab) * (1 - pred)).sum().item())
        fp += float(((1 - lab) * pred).sum().item())
        fn += float((lab * (1 - pred)).sum().item())
        n_batches += 1
    prec = tp / (tp + fp + 1e-5)
    rec  = tp / (tp + fn + 1e-5)
    f1   = 2 * (prec * rec) / (prec + rec + 1e-6)
    avg_loss = total_loss / max(1, n_batches)

    # --- restore original mode ---
    if was_training:
        model.train()

    return avg_loss, f1, f1  # keep triple shape; here mae==acc==F1 by convention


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
            try:
                return int(part.split("=")[-1])
            except Exception:
                continue
    return -1

def _scan_best_ckpt(dirpath: str) -> Optional[str]:
    if not dirpath or not os.path.isdir(dirpath):
        return None
    best_path, best_val = None, float("inf")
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


# ----------------------------
# Callback: print TF-like full metrics every --log epochs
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
        tr_loss, tr_acc, _ = evaluate_loader_full(pl_module, self.train_loader, self.time_major, device)
        va_loss, va_acc, _ = evaluate_loader_full(pl_module, self.valid_loader, self.time_major, device)
        te_loss, te_acc, _ = evaluate_loader_full(pl_module, self.test_loader,  self.time_major, device)

        print(f"valid prec/rec are computed inside validation_step logs (see CSV).")
        print(
            "Epochs {:03d}, train loss: {:0.2f}, train acc: {:0.2f}, "
            "valid loss: {:0.2f}, valid acc: {:0.2f}, "
            "test loss: {:0.2f}, test acc: {:0.2f}".format(
                e, tr_loss, tr_acc, va_loss, va_acc, te_loss, te_acc
            )
        )
        # ensure next epoch runs in train mode (redundant with restore above, but safe)
        pl_module.train()


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=35, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--inc", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader returns [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0)

    # Logging cadence (validate/print every N epochs, like TF log_period)
    parser.add_argument("--log", type=int, default=10)

    # LR & sparsity (no schedulers to match TF)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sparsity", type=float, default=0.0)

    # SpikeLTC knobs
    parser.add_argument("--output_type", default="voltage", choices=["filtered", "spikes", "voltage"])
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
    parser.add_argument("--ltc_w_min", type=float, default=1e-10)
    parser.add_argument("--ltc_w_max", type=float, default=1000)
    parser.add_argument("--ltc_gleak_min", type=float, default=1e-10)
    parser.add_argument("--ltc_gleak_max", type=float, default=1000)
    parser.add_argument("--ltc_cm_t_min", type=float, default=1e-10)
    parser.add_argument("--ltc_cm_t_max", type=float, default=1000)
    parser.add_argument("--fix_cm", type=str, default=None)
    parser.add_argument("--fix_gleak", type=str, default=None)
    parser.add_argument("--fix_vleak", type=str, default=None)

    args = parser.parse_args()

    tm = bool(args.time_major)
    train_loader, valid_loader, test_loader, feat_dim = ozone_splits(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        inc=args.inc,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )

    # SpikeLTC config
    spike_cfg = dict(
        output_type=args.output_type,
        ode_unfolds=args.ode_unfolds,
        use_adaptation=bool(args.use_adaptation),
        tau_syn=args.tau_syn,
        tau_adapt=args.tau_adapt,
        tau_out=args.tau_out,
        surrogate_slope=args.surrogate_slope,
    )

    model = OzoneLightning(
        model_type=args.model,
        input_dim=feat_dim,
        hidden_units=args.size,
        lr=args.lr,                      # 0.01 for (Spike)LTC, 0.001 for LSTM if None
        time_major=tm,
        sparsity=args.sparsity,
        spike_cfg=spike_cfg if args.model == "spike_ltc" else None,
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

    # Checkpoints: best val_loss (like TF "save best")
    ckpt_dir = os.path.join("tf_sessions", "ozone", args.model)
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

    # CSV logger
    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"ozone_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)

    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    # Device selection: mimic TF CPU if requested or CUDA masked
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
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)
        best_epoch = _epoch_from_ckpt_path(best_path)
    else:
        best_epoch = -1

    device = torch.device("cuda" if (accelerator != "cpu" and torch.cuda.is_available()) else "cpu")
    tr_loss, tr_acc, _ = evaluate_loader_full(model, train_loader, tm, device)
    va_loss, va_acc, _ = evaluate_loader_full(model, valid_loader, tm, device)
    te_loss, te_acc, _ = evaluate_loader_full(model, test_loader,  tm, device)

    epoch_label = f"{best_epoch:03d}" if best_epoch >= 0 else "N/A"
    print(
        f"Best epoch {epoch_label} [source: {source or 'none'}], "
        f"train loss: {tr_loss:.2f}, train acc: {tr_acc:.2f}, "
        f"valid loss: {va_loss:.2f}, valid acc: {va_acc:.2f}, "
        f"test loss: {te_loss:.2f}, test acc: {te_acc:.2f}"
    )

    # CSV like TF
    results_dir = os.path.join("results", "ozone")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}_{int(100*args.sparsity):02d}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train acc, valid loss, valid acc, test loss, test acc\n")
    with open(csv_path, "a") as f:
        f.write(f"{max(best_epoch, -1):08d}, {tr_loss:.8f}, {tr_acc:.8f}, {va_loss:.8f}, {va_acc:.8f}, {te_loss:.8f}, {te_acc:.8f}\n")


if __name__ == "__main__":
    main()
