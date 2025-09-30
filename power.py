# power_spike_ltc.py
import os
import re
import glob
import argparse
from typing import List, Tuple, Optional, Dict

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


# =========================
# Power dataset (TF parity)
# =========================
def _convert_to_floats(feature_col: List[str], memory: List[float]) -> Tuple[List[float], List[float]]:
    # Same logic as TF: impute "?" / "\n" / "" with last-seen (memory[i])
    for i in range(len(feature_col)):
        v = feature_col[i].strip()
        if v in {"?", "\n", ""}:
            feature_col[i] = memory[i]
        else:
            try:
                fv = float(v)
            except Exception:
                fv = memory[i]
            feature_col[i] = fv
            memory[i] = fv
    return feature_col, memory


def _load_power_arrays(power_txt_path: str = "data/power/household_power_consumption.txt") -> Tuple[np.ndarray, np.ndarray]:
    all_x_cols = []
    with open(power_txt_path, "r") as f:
        lineno = -1
        memory = [float(i) for i in range(7)]  # identical init
        for line in f:
            lineno += 1
            if lineno == 0:
                continue  # header
            arr = line.split(";")
            if len(arr) < 8:
                continue
            feature_col = arr[2:]  # 7 columns
            feature_col, memory = _convert_to_floats(feature_col, memory)
            all_x_cols.append(np.array(feature_col, dtype=np.float32))

    if not all_x_cols:
        raise FileNotFoundError(f"No usable rows parsed from {power_txt_path}")

    all_x = np.stack(all_x_cols, axis=0).astype(np.float32)  # [N,7]
    mean = np.mean(all_x, axis=0, keepdims=True)
    std = np.std(all_x, axis=0, keepdims=True)
    std[std == 0] = 1.0
    all_x = (all_x - mean) / std

    all_y = all_x[:, 0:1]  # target is col 0 (normalized)
    all_x = all_x[:, 1:]   # inputs are cols 1..6
    return all_x.astype(np.float32), all_y.astype(np.float32)


def _cut_in_sequences(x: np.ndarray, y: np.ndarray, seq_len: int, inc: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    # Mirrors TF: non-overlap if inc == seq_len
    xs, ys = [], []
    n = x.shape[0]
    if n < seq_len:
        return xs, ys
    for s in range(0, n - seq_len, inc):
        start = s
        end = start + seq_len
        xs.append(x[start:end])  # [T,6]
        ys.append(y[start:end])  # [T,1]
    return xs, ys


class PowerSequenceDataset(Dataset):
    def __init__(self, x_list: List[np.ndarray], y_list: List[np.ndarray]):
        assert len(x_list) == len(y_list)
        self.xs, self.ys = x_list, y_list

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.xs[idx].astype(np.float32))  # [T,6]
        y = torch.from_numpy(self.ys[idx].astype(np.float32))  # [T,1]
        return x, y


def _collate_time_major(batch, time_major: bool):
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)  # [B,T,D]
    y = torch.stack(ys, dim=0)  # [B,T,1]
    if time_major:
        x = x.transpose(0, 1)   # [T,B,D]
        y = y.transpose(0, 1)   # [T,B,1]
    return x, y


def build_power_dataloaders(
    power_txt_path: str = "data/power/household_power_consumption.txt",
    seq_len: int = 32,
    inc: Optional[int] = None,               # None -> seq_len (non-overlap)
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = True,
):
    x_all, y_all = _load_power_arrays(power_txt_path)
    if inc is None:
        inc = seq_len

    xs, ys = _cut_in_sequences(x_all, y_all, seq_len=seq_len, inc=inc)
    if not xs:
        raise ValueError("No sequences produced. Try reducing seq_len.")

    total_seqs = len(xs)
    print(f"train_x.shape: ({seq_len}, {total_seqs}, 6)")
    print(f"train_y.shape: ({seq_len}, {total_seqs}, 1)")
    print(f"Total number of training sequences: {total_seqs}")

    # TF split: fixed seed & ratios
    perm = np.random.RandomState(23489).permutation(total_seqs)
    valid_size = int(0.1 * total_seqs)
    test_size = int(0.15 * total_seqs)

    valid_idx = perm[:valid_size]
    test_idx  = perm[valid_size:valid_size + test_size]
    train_idx = perm[valid_size + test_size:]

    def _subset(lst, idxs): return [lst[i] for i in idxs]

    train_ds = PowerSequenceDataset(_subset(xs, train_idx), _subset(ys, train_idx))
    valid_ds = PowerSequenceDataset(_subset(xs, valid_idx), _subset(ys, valid_idx))
    test_ds  = PowerSequenceDataset(_subset(xs, test_idx),  _subset(ys, test_idx))

    collate_fn = (lambda b: _collate_time_major(b, time_major=time_major))
    persistent = bool(num_workers)

    # TF iterate_train drops the last partial batch -> drop_last=True
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn,
        persistent_workers=persistent
    )

    input_dim = 6
    output_dim = 1
    return train_loader, valid_loader, test_loader, input_dim, output_dim


# ==================================
# Model (SpikeLTC/LSTM) + Linear(1)
# ==================================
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
    return float(s)


class Seq2SeqLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,
        hidden_units: int,
        output_dim: int,
        lr: Optional[float] = None,
        time_major: bool = True,
        sparsity: float = 0.0,
        spike_cfg: Optional[Dict] = None,   # kwargs for SpikeLTC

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
        # Match TF defaults: 0.01 for (Spike)LTC, 0.001 for LSTM when lr is None
        if lr is None:
            lr = 0.01 if model_type.lower() in ("ltc", "spike_ltc") else 0.001

        self.save_hyperparameters()
        self.time_major = time_major
        self.criterion = nn.MSELoss()

        mt = model_type.lower()
        if mt in ("spike_ltc", "ltc"):
            assert SpikeLTC is not None, "Please install `ncps` to use SpikeLTC."
            cfg = dict(
                return_sequences=True,
                batch_first=True,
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

        self.head = nn.Linear(core_out_dim, output_dim)  # -> 1
        self.lr = lr
        self._sparsity = float(sparsity)
        self._masks: Dict[str, torch.Tensor] = {}

        # --- init head like TF Dense(TruncatedNormal) ---
        try:
            nn.init.trunc_normal_(self.head.weight, std=0.05)
        except Exception:
            nn.init.normal_(self.head.weight, std=0.05)
            with torch.no_grad():
                self.head.weight.clamp_(-0.1, 0.1)
        nn.init.zeros_(self.head.bias)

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

        # weights
        for name in ("w_rec", "w_sens", "w", "sensory_w"):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, wmin, wmax)

        # cm / gleak
        for name, lo, hi in (("cm", cmin, cmax), ("gleak", gmin, gmax)):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                self._uniform_fill_(p, lo, hi)

        # fixed constants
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
        # Always [B,T,D_in] -> [B,T,D_out]
        out, _ = self.core(x)
        return self.head(out)

    def _prep_batch(self, batch):
        x, y = batch
        if self.time_major:   # [T,B,D] -> [B,T,D]
            x = x.transpose(0, 1)
            y = y.transpose(0, 1)
        return x, y

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        mae = torch.mean(torch.abs(y_hat - y))  # TF "accuracy"
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("mae",  mae,  prog_bar=False, on_step=True, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        mae = torch.mean(torch.abs(y_hat - y))
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("val_mae",  mae,  prog_bar=False, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def test_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        mae = torch.mean(torch.abs(y_hat - y))
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        self.log("test_mae",  mae,  prog_bar=False, on_step=False, on_epoch=True, logger=True, batch_size=x.size(0))
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def on_fit_start(self):
        # Apply sparsity mask once (like TF not having bias masks), clamp once initially
        if self._sparsity > 0:
            rng = torch.Generator(device=self.device)
            for name, p in self.named_parameters():
                if (p.ndim >= 2) and ("bias" not in name):
                    mask = (torch.rand_like(p, generator=rng) > self._sparsity).float()
                    self._masks[name] = mask.to(self.device)
                    with torch.no_grad():
                        p.mul_(self._masks[name])
                    self.print(f"[sparsity] Apply mask on {name} with level {self._sparsity:.2f}")
        self._force_init_ltc_params()
        self._force_clamp_ltc_params()

    # Version-safe optimizer_step (Lightning v1/v2)
    def optimizer_step(self, *args, **kwargs):
        optimizer = kwargs.get("optimizer", args[2] if len(args) > 2 else None)
        opt_closure = kwargs.get("optimizer_closure", args[3] if len(args) > 3 else None)
        if optimizer is None:
            # fallback
            optimizers = self.optimizers()
            optimizer = optimizers if isinstance(optimizers, torch.optim.Optimizer) else optimizers[0]
        if opt_closure is not None:
            optimizer.step(closure=opt_closure)
        else:
            optimizer.step()
        # Apply constraints AFTER optimizer updates (TF-like)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._masks:
                    p.mul_(self._masks[name])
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


# =====================
# Eval / printing utils
# =====================
@torch.no_grad()
def evaluate_loader_full(model: nn.Module, dataloader: DataLoader, time_major: bool, device: torch.device):
    """
    Returns (mse, mae, acc) where 'acc' is MAE (to mirror TF naming).
    Preserves and restores model.training to avoid leaving it in eval().
    """
    prev_training = model.training
    model.eval()
    sse = 0.0
    sae = 0.0
    n_elem = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        if time_major:
            x = x.transpose(0, 1)   # [B,T,D]
            y = y.transpose(0, 1)
        y_hat = model(x)
        diff = y_hat - y
        sse += torch.sum(diff * diff).item()
        sae += torch.sum(torch.abs(diff)).item()
        n_elem += y.numel()
    mse = sse / max(1, n_elem)
    mae = sae / max(1, n_elem)
    model.train(prev_training)
    return mse, mae, mae  # acc == mae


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


def load_best_weights_into(model: pl.LightningModule, ckpt_path: str, map_location="cpu"):
    ckpt = torch.load(ckpt_path, map_location=map_location)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        print("[WARN] Ignored unexpected keys:", unexpected)
    if missing:
        print("[WARN] Missing keys (left as init):", missing)
    return model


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
        prev_mode = pl_module.training
        train_mse, train_mae, _ = evaluate_loader_full(pl_module, self.train_loader, self.time_major, device)
        val_mse,   val_mae,   _ = evaluate_loader_full(pl_module, self.valid_loader, self.time_major, device)
        test_mse,  test_mae,  _ = evaluate_loader_full(pl_module, self.test_loader,  self.time_major, device)
        pl_module.train(prev_mode)
        # ---- more precise formatting (6 decimals) ----
        print(
            "Epochs {:03d}, train loss: {:.6f}, train mae: {:.6f}, "
            "valid loss: {:.6f}, valid mae: {:.6f}, "
            "test loss: {:.6f}, test mae: {:.6f}".format(
                e, train_mse, train_mae, val_mse, val_mae, test_mse, test_mae
            )
        )


# =====
# Main
# =====
def main():
    parser = argparse.ArgumentParser()
    # Data / I/O
    parser.add_argument("--power_path", default="data/power/household_power_consumption.txt")
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=32, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=32)
    # Strict TF parity: non-overlap -> inc = seq_len
    parser.add_argument("--inc", type=int, default=0, help="0 -> use seq_len (non-overlap)")

    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader yields [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0, help="force CPU to mimic TF script")
    # Logging cadence like TF (default 1 in your TF CLI)
    parser.add_argument("--log", type=int, default=10)

    # LR & sparsity
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sparsity", type=float, default=0.0)

    # SpikeLTC knobs (kept intact)
    parser.add_argument("--output_type", default="voltage", choices=["filtered", "spikes", "voltage"])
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

    tm = bool(args.time_major)
    inc = args.seq_len if args.inc == 0 else args.inc  # force non-overlap by default

    # ---------- Data (Power) ----------
    train_loader, valid_loader, test_loader, in_dim, out_dim = build_power_dataloaders(
        power_txt_path=args.power_path,
        seq_len=args.seq_len,
        inc=inc,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )

    # ---------- Model ----------
    spike_cfg = dict(
        output_type=args.output_type,
        ode_unfolds=args.ode_unfolds,
        use_adaptation=bool(args.use_adaptation),
        tau_syn=args.tau_syn,
        tau_adapt=args.tau_adapt,
        tau_out=args.tau_out,
        surrogate_slope=args.surrogate_slope,
    )

    model = Seq2SeqLightning(
        model_type=args.model,
        input_dim=in_dim,
        hidden_units=args.size,
        output_dim=out_dim,
        lr=args.lr,                      # 0.01 for (Spike)LTC, 0.001 for LSTM if None
        time_major=tm,
        sparsity=args.sparsity,
        spike_cfg=spike_cfg if args.model == "spike_ltc" else None,
        # init/clamp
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

    # ---------- Checkpoints / Logger (match TF directories) ----------
    ckpt_dir = os.path.join("tf_sessions", "power", args.model)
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

    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"power_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)

    # TF-like periodic eval print (valid+test every --log epochs)
    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    # ---------- Accelerator ----------
    if bool(args.cpu_only) or os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        accelerator = "cpu"
        devices = 1
    else:
        accelerator = "auto"
        devices = "auto"

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        log_every_n_steps=1,
        check_val_every_n_epoch=max(1, args.log),  # validate on same cadence as TF logging
        callbacks=[ckpt_cb, tf_like_cb],
        enable_progress_bar=True,
        deterministic=False,
        enable_model_summary=False,
        accelerator=accelerator,
        devices=devices,
        logger=logger,
    )

    # ---------- Train ----------
    trainer.fit(model, train_loader, valid_loader)

    # ---------- Restore best & Final eval ----------
    best_path, source = get_best_ckpt_path(ckpt_cb)
    if not best_path:
        best_model = model
        best_epoch = -1
    else:
        load_best_weights_into(model, best_path, map_location="cpu")
        best_model = model
        best_epoch = _epoch_from_ckpt_path(best_path)

    device = torch.device("cuda" if (accelerator != "cpu" and torch.cuda.is_available()) else "cpu")
    best_model = best_model.to(device)
    train_mse, train_mae, _ = evaluate_loader_full(best_model, train_loader, tm, device)
    val_mse,   val_mae,   _ = evaluate_loader_full(best_model, valid_loader, tm, device)
    test_mse,  test_mae,  _ = evaluate_loader_full(best_model, test_loader,  tm, device)

    epoch_label = f"{best_epoch:03d}" if best_epoch >= 0 else "N/A"
    # ---- more precise formatting (6 decimals) ----
    print(
        f"Best epoch {epoch_label} "
        f"train loss: {train_mse:.6f}, train mae: {train_mae:.6f}, "
        f"valid loss: {val_mse:.6f}, valid mae: {val_mae:.6f}, "
        f"test loss: {test_mse:.6f}, test mae: {test_mae:.6f}"
    )

    # ---------- CSV (TF-compatible) ----------
    results_dir = os.path.join("results", "power")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train mae, valid loss, valid mae, test loss, test mae\n")
    with open(csv_path, "a") as f:
        f.write(f"{max(best_epoch, -1):08d}, {train_mse:.8f}, {train_mae:.8f}, "
                f"{val_mse:.8f}, {val_mae:.8f}, {test_mse:.8f}, {test_mae:.8f}\n")


if __name__ == "__main__":
    main()
