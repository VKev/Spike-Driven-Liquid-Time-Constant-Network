# smnist_pl.py
import os
import re
import glob
import argparse
from typing import Optional, Dict, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import CSVLogger

# Use TF just for MNIST loading to match your original code path
import tensorflow as tf

# Optional: better GPU matmul perf on Ampere+
try:
    torch.set_float32_matmul_precision("medium")
except Exception:
    pass


# ----------------------------
# Grad-norm helper (optional)
# ----------------------------
def compute_step_grad_norms(model: nn.Module) -> Dict[str, float]:
    norms = {}
    for name, p in model.named_parameters():
        nm = name
        if "cell." in nm:
            nm = nm.split("cell.", 1)[1]
        elif nm.startswith("core."):
            nm = nm[len("core."):]
        norms[nm] = 0.0 if (p.grad is None) else p.grad.norm().item()
    return norms


# ----------------------------
# SMNIST data (same split/shape as TF code)
# ----------------------------
def _load_smnist():
    (train_x, train_y), (test_x, test_y) = tf.keras.datasets.mnist.load_data()
    train_x = train_x.astype(np.float32) / 255.0
    test_x  = test_x.astype(np.float32)  / 255.0

    train_split = int(0.9 * train_x.shape[0])  # 90% train, 10% valid (on original train set)
    valid_x = train_x[train_split:]
    train_x = train_x[:train_split]
    valid_y = train_y[train_split:]
    train_y = train_y[:train_split]

    # Shapes: [N, 28, 28], labels [N]
    train_x = train_x.reshape([-1, 28, 28])
    valid_x = valid_x.reshape([-1, 28, 28])
    test_x  = test_x.reshape([-1, 28, 28])

    return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)


class SMNISTDataset(Dataset):
    """
    Each item: (x[T=28, D=28], y)  — one label per sequence
    """
    def __init__(self, x: np.ndarray, y: np.ndarray):
        assert x.ndim == 3 and x.shape[1:] == (28, 28)
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx], dtype=torch.long)


def smnist_loaders(
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = True,
):
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = _load_smnist()

    ds_train = SMNISTDataset(train_x, train_y)
    ds_valid = SMNISTDataset(valid_x, valid_y)
    ds_test  = SMNISTDataset(test_x,  test_y)

    def _collate(batch, tm=time_major):
        xs, ys = zip(*batch)                  # xs: list of [28,28]
        x = torch.stack(xs, dim=0)            # [B, 28, 28]
        y = torch.stack(ys, dim=0)            # [B]
        x = x  # already sequences of length 28 with feature-dim 28
        # Reinterpret as [B,T,D] = [B,28,28], swap to [T,B,D] if time_major
        if tm:
            x = x.transpose(0, 1)             # [T=28, B, D=28]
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
    print(f"Total number of validation sequences: {len(ds_valid)}")
    print(f"Total number of test sequences: {len(ds_test)}")

    # feature dim is 28 (columns), sequence length is 28 (rows)
    return train_loader, valid_loader, test_loader, 28


# ----------------------------
# Model (SpikeLTC or LSTM) + last-step head -> 10 logits
# ----------------------------
try:
    from ncps.torch import SpikeLTC  # keep your model
except Exception:
    SpikeLTC = None
    print("[WARN] ncps.torch.SpikeLTC not found. Install `ncps` to use spiking LTC.")


def _parse_optional_float(x: Optional[str]):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("none", "null", "nan", ""):
        return None
    return float(s)


class SMnistLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,             # 28
        hidden_units: int,
        lr: Optional[float] = None, # 0.005 for SpikeLTC, 0.001 for LSTM if None (match TF logic)
        time_major: bool = True,
        # SpikeLTC knobs (kept as requested)
        spike_cfg: Optional[Dict] = None,
        # LTC-style init & clamp (safe no-ops for non-LTC)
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
        mt = model_type.lower()
        if lr is None:
            lr = 0.005 if mt in ("spike_ltc", "ltc") else 0.001  # mirror TF
        self.save_hyperparameters()
        self.time_major = time_major
        self.lr = float(lr)

        # ------- core -------
        if mt in ("spike_ltc", "ltc"):
            assert SpikeLTC is not None, "Please install `ncps` to use SpikeLTC."
            cfg = dict(
                return_sequences=True,
                batch_first=True,      # we will feed [B,T,D] into the core
                output_type="voltage",
                ode_unfolds=6,
                use_adaptation=True,
                tau_syn=0.05,
                tau_adapt=0.2,
                tau_out=0.05,
                surrogate_slope=10.0,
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

        self.head = nn.Linear(core_out_dim, 10)  # 10 classes

        # Loss/metric to mirror TF: CrossEntropy + accuracy
        self.criterion = nn.CrossEntropyLoss()

        # For epoch-avg loss printing
        self._epoch_loss_sum: float = 0.0
        self._epoch_step_count: int = 0

        # LTC param bookkeeping
        self._ltc_bounds = dict(w=(w_min_value, w_max_value),
                                gleak=(gleak_min_value, gleak_max_value),
                                cm=(cm_min_value, cm_max_value))
        self._ltc_inits  = dict(w=(w_init_min, w_init_max),
                                cm=(cm_init_min, cm_init_max),
                                gleak=(gleak_init_min, gleak_init_max),
                                fix_cm=fix_cm, fix_gleak=fix_gleak, fix_vleak=fix_vleak)
        self._force_init_ltc_params()

    # ------- LTC helpers (safe if non-LTC) -------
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
        x, y = batch  # x: [T,B,28] or [B,T,28]; y: [B]
        if self.time_major:
            x = x.transpose(0, 1)  # -> [B,T,28]
        return x, y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,28] -> out: [B,10] (last time-step)
        if isinstance(self.core, nn.LSTM):
            out, _ = self.core(x)        # [B,T,H]
        else:
            out, _ = self.core(x)        # SpikeLTC: [B,T,H]
        last = out[:, -1, :]             # take last step (mirror TF unstack[-1])
        logits = self.head(last)         # [B,10]
        return logits

    def _loss_and_acc(self, logits: torch.Tensor, y: torch.Tensor):
        loss = self.criterion(logits, y)                     # CE over classes
        pred = logits.argmax(dim=-1)                         # [B]
        acc  = (pred.eq(y)).float().mean()                   # scalar in [0,1]
        return loss, acc

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_and_acc(logits, y)

        # epoch-avg loss accounting (TF-style print)
        self._epoch_loss_sum += float(loss.item())
        self._epoch_step_count += 1

        # log like TF
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=x.size(0))
        self.log("acc",  acc,  prog_bar=False, on_step=True, on_epoch=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_and_acc(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("val_acc",  acc,  prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        return {"val_loss": loss, "val_acc": acc}

    def test_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        logits = self.forward(x)
        loss, acc = self._loss_and_acc(logits, y)
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("test_acc",  acc,  prog_bar=False, on_step=False, on_epoch=True, batch_size=x.size(0))
        return {"test_loss": loss, "test_acc": acc}

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def on_train_epoch_start(self):
        self._epoch_loss_sum = 0.0
        self._epoch_step_count = 0

    def on_after_backward(self):
        # Optional: grad norms per step
        _ = compute_step_grad_norms(self)
        # Clamp LTC params
        self._force_clamp_ltc_params()

    def on_train_epoch_end(self):
        # TF-like epoch avg loss print
        avg_loss = (self._epoch_loss_sum / max(1, self._epoch_step_count))
        epoch_idx = int(self.current_epoch)
        print(f"\nEpoch {epoch_idx:03d} - avg_loss: {avg_loss:.6f}")


# ----------------------------
# Full-dataloader evaluation (loss & accuracy)
# ----------------------------
@torch.no_grad()
def evaluate_loader_full(model: pl.LightningModule, dataloader: DataLoader, time_major: bool, device: torch.device):
    was_training = model.training
    model.eval().to(device)

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    ce = nn.CrossEntropyLoss()
    for x, y in dataloader:
        if time_major:
            x = x.transpose(0, 1)  # -> [B,T,28]
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        total_loss += float(loss.item())
        pred = logits.argmax(dim=-1)
        total_correct += int((pred == y).sum().item())
        total_count  += int(y.numel())
    avg_loss = total_loss / max(1, len(dataloader))
    acc = (total_correct / max(1, total_count))
    if was_training:
        model.train()
    return avg_loss, acc, acc  # keep triple shape to mirror earlier utils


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
    best_path, best_val = None, -float("inf")   # monitor val_acc (maximize)
    for p in glob.glob(os.path.join(dirpath, "*.ckpt")):
        base = os.path.basename(p)
        if base.startswith("epoch=") and "-val_acc=" in base and base.endswith(".ckpt"):
            try:
                val_str = base.split("-val_acc=")[1].split(".ckpt")[0]
                v = float(val_str)
            except Exception:
                continue
            if v > best_val:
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
# Callback: TF-like periodic print (every --log epochs, including epoch 0)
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
        if e % self.period != 0 and e != 0:
            return
        device = pl_module.device
        tr_loss, tr_acc, _ = evaluate_loader_full(pl_module, self.train_loader, self.time_major, device)
        va_loss, va_acc, _ = evaluate_loader_full(pl_module, self.valid_loader, self.time_major, device)
        te_loss, te_acc, _ = evaluate_loader_full(pl_module, self.test_loader,  self.time_major, device)

        print(
            "Epochs {:03d}, train loss: {:0.2f}, train accuracy: {:0.2f}%, "
            "valid loss: {:0.2f}, valid accuracy: {:0.2f}%, "
            "test loss: {:0.2f}, test accuracy: {:0.2f}%".format(
                e, tr_loss, tr_acc * 100.0, va_loss, va_acc * 100.0, te_loss, te_acc * 100.0
            )
        )
        pl_module.train()


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    # Data / I/O
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=32, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader yields [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0)

    # Logging cadence (validate/print every N epochs, like TF log_period)
    parser.add_argument("--log", type=int, default=10)

    # LR (None -> 0.005 for SpikeLTC, 0.001 for LSTM)
    parser.add_argument("--lr", type=float, default=None)

    # SpikeLTC knobs (kept)
    parser.add_argument("--output_type", default="filtered", choices=["filtered", "spikes", "voltage"])
    parser.add_argument("--ode_unfolds", type=int, default=6)
    parser.add_argument("--use_adaptation", type=int, default=1)
    parser.add_argument("--tau_syn", type=float, default=0.05)
    parser.add_argument("--tau_adapt", type=float, default=0.2)
    parser.add_argument("--tau_out", type=float, default=0.05)
    parser.add_argument("--surrogate_slope", type=float, default=10.0)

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
    train_loader, valid_loader, test_loader, feat_dim = smnist_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )

    # SpikeLTC config passthrough
    spike_cfg = dict(
        output_type=args.output_type,
        ode_unfolds=args.ode_unfolds,
        use_adaptation=bool(args.use_adaptation),
        tau_syn=args.tau_syn,
        tau_adapt=args.tau_adapt,
        tau_out=args.tau_out,
        surrogate_slope=args.surrogate_slope,
    )

    model = SMnistLightning(
        model_type=args.model,
        input_dim=feat_dim,                 # 28
        hidden_units=args.size,
        lr=args.lr,
        time_major=tm,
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

    # Checkpoints: best validation accuracy (mirror TF best_valid_accuracy)
    ckpt_dir = os.path.join("tf_sessions", "smnist", args.model)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_kwargs = dict(
        dirpath=ckpt_dir,
        filename="epoch={epoch:03d}-val_acc={val_acc:.6f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    try:
        ckpt_cb = ModelCheckpoint(auto_insert_metric_name=False, **ckpt_kwargs)
    except TypeError:
        ckpt_cb = ModelCheckpoint(**ckpt_kwargs)

    # CSV logger
    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"smnist_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)

    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    # Device selection (match TF CPU option)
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

    # Restore best (like TF restore best_valid_accuracy)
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
        f"train loss: {tr_loss:.2f}, train accuracy: {tr_acc*100.0:.2f}%, "
        f"valid loss: {va_loss:.2f}, valid accuracy: {va_acc*100.0:.2f}%, "
        f"test loss: {te_loss:.2f}, test accuracy: {te_acc*100.0:.2f}%"
    )

    # CSV like TF
    results_dir = os.path.join("results", "smnist")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train accuracy, valid loss, valid accuracy, test loss, test accuracy\n")
    with open(csv_path, "a") as f:
        f.write(f"{max(best_epoch, -1):03d}, {tr_loss:.2f}, {tr_acc*100.0:.2f}, {va_loss:.2f}, {va_acc*100.0:.2f}, {te_loss:.2f}, {te_acc*100.0:.2f}\n")


if __name__ == "__main__":
    main()
