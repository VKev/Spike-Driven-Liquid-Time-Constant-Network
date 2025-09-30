import os
import re
import glob
import warnings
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


# ----------------------------
# Data: (x_t..x_{t+T-1}) -> (x_{t+1}..x_{t+T})
# ----------------------------
def cut_in_sequences(arr: np.ndarray, seq_len: int, inc: int = 10) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    xs, ys = [], []
    n = arr.shape[0]
    if n < seq_len + 1:
        return xs, ys
    for s in range(0, n - seq_len - 1, inc):
        start = s
        end = start + seq_len
        xs.append(arr[start:end])         # [T, D]
        ys.append(arr[start+1:end+1])     # [T, D]
    return xs, ys


def _sorted_trace_files(data_dir: str) -> List[str]:
    """
    Collect .npy files under data_dir/cheetah, sorted.
    Tries 'trace_*.npy' then '*.npy'.
    """
    cheetah_dir = os.path.join(data_dir, "cheetah")
    pattern1 = os.path.join(cheetah_dir, "trace_*.npy")
    files = sorted(glob.glob(pattern1))
    if not files:
        pattern2 = os.path.join(cheetah_dir, "*.npy")
        files = sorted(glob.glob(pattern2))
    if not files:
        raise FileNotFoundError(f"No .npy files found at {os.path.join(cheetah_dir, '*.npy')}")
    return files


class CheetahSequenceDataset(Dataset):
    """
    Eagerly loads files, cuts into pairs, stores in RAM.
    Returns tensors [T, D] (float32).
    """
    def __init__(self, files: List[str], seq_len: int = 32, inc: int = 10):
        self.seq_len = int(seq_len)
        self.inc = int(inc)
        self.pairs: List[Tuple[np.ndarray, np.ndarray]] = []

        feat_dim = None
        kept_files = 0
        for f in files:
            arr = np.load(f).astype(np.float32)  # [N, D]
            if arr.ndim != 2:
                raise ValueError(f"File {f} must be 2D [T, D], got {arr.shape}")

            if feat_dim is None:
                feat_dim = arr.shape[1]
            elif arr.shape[1] != feat_dim:
                raise ValueError(f"Feature dim mismatch: {f} has {arr.shape[1]}, expected {feat_dim}")

            xs, ys = cut_in_sequences(arr, self.seq_len, self.inc)
            if xs:
                self.pairs.extend(zip(xs, ys))
                kept_files += 1
            else:
                warnings.warn(f"[Dataset] Skipping {f}: length {arr.shape[0]} < {self.seq_len+1}")

        if not self.pairs:
            raise ValueError("No sequences were generated. Check files/seq_len/inc.")

        self.feat_dim = feat_dim
        print(f"[Dataset] files={len(files)}, used={kept_files}, pairs={len(self.pairs)}, feat_dim={self.feat_dim}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_np, y_np = self.pairs[idx]   # [T, D], [T, D]
        x = torch.from_numpy(x_np)     # float32
        y = torch.from_numpy(y_np)
        return x, y


def _collate_time_major(batch: List[Tuple[torch.Tensor, torch.Tensor]], time_major: bool = False):
    """
    Default: [B, T, D]. If time_major=True: [T, B, D].
    """
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)  # [B, T, D]
    y = torch.stack(ys, dim=0)  # [B, T, D]
    if time_major:
        x = x.transpose(0, 1)    # [T, B, D]
        y = y.transpose(0, 1)    # [T, B, D]
    return x, y


# --- top-level collate fns (pickle-safe for Windows workers) ---
def collate_time_major_true(batch):
    return _collate_time_major(batch, True)


def collate_time_major_false(batch):
    return _collate_time_major(batch, False)


def build_cheetah_dataloaders(
    data_dir: str = "data",
    seq_len: int = 32,
    inc: int = 10,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
    time_major: bool = False,
):
    """
    Returns train_loader, valid_loader, test_loader, feat_dim
    Split: valid[:5], test[5:15], train[15:25] (like TF)
    """
    files = _sorted_trace_files(data_dir)

    valid_files = files[:5]
    test_files  = files[5:15]
    train_files = files[15:25]

    if not (train_files and test_files and valid_files):
        raise ValueError(f"Need >= 25 files for split, found {len(files)}.")

    train_ds = CheetahSequenceDataset(train_files, seq_len=seq_len, inc=inc)
    valid_ds = CheetahSequenceDataset(valid_files, seq_len=seq_len, inc=inc)
    test_ds  = CheetahSequenceDataset(test_files,  seq_len=seq_len, inc=inc)

    collate_fn = collate_time_major_true if time_major else collate_time_major_false
    persistent = bool(num_workers)  # keep workers alive between epochs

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
    return train_loader, valid_loader, test_loader, train_ds.feat_dim


# ----------------------------
# Model (SpikeLTC or LSTM) + Linear head -> feat_dim (like Dense(17))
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


class Seq2SeqLightning(pl.LightningModule):
    def __init__(
        self,
        model_type: str,
        input_dim: int,
        hidden_units: int,
        output_dim: int,
        lr: Optional[float] = None,
        time_major: bool = False,
        sparsity: float = 0.0,
        spike_cfg: Optional[Dict] = None,   # dict with SpikeLTC kwargs
        # LTC-style init & clamp (param names match your model)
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
        # Match TF: 0.01 for LTC-like, 0.001 for LSTM
        if lr is None:
            lr = 0.01 if model_type.lower() in ("ltc", "spike_ltc") else 0.001

        # Save all init args (including spike_cfg) so re-load is identical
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
                # defaults; overridden by spike_cfg if provided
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

        # Head ~ tf.layers.Dense(17)
        self.head = nn.Linear(core_out_dim, output_dim)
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

        # Apply LTC-style initialization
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
        Always expects [B, T, D] and returns [B, T, D_out].
        """
        if isinstance(self.core, nn.LSTM):
            out, _ = self.core(x)      # [B, T, H]
        else:
            out, _ = self.core(x)      # [B, T, H]
        y_hat = self.head(out)         # [B, T, D_out]
        return y_hat

    def _prep_batch(self, batch):
        x, y = batch
        if self.time_major:            # [T,B,D] -> [B,T,D]
            x = x.transpose(0, 1)
            y = y.transpose(0, 1)
        return x, y

    def training_step(self, batch, batch_idx):
        x, y = self._prep_batch(batch)
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        mae = torch.mean(torch.abs(y_hat - y))  # "accuracy" in the TF script sense (lower is better)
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

        # ---- weights ----
        for name in ("w_rec", "w_sens", "w", "sensory_w"):
            p = getattr(cell, name, None)
            if isinstance(p, torch.nn.Parameter):
                p.data.clamp_(wmin, wmax)

        # ---- gleak / cm ----
        p = getattr(cell, "gleak", None)
        if isinstance(p, torch.nn.Parameter):
            p.data.clamp_(gmin, gmax)
        p = getattr(cell, "cm", None)
        if isinstance(p, torch.nn.Parameter):
            p.data.clamp_(cmin, cmax)

    def on_after_backward(self):
        # Re-apply sparsity masks & LTC clamps each step
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._masks:
                    p.mul_(self._masks[name])
        self._force_clamp_ltc_params()


# ----------------------------
# Eval helpers (to print like TF summary)
# ----------------------------
@torch.no_grad()
def evaluate_loader_full(model: nn.Module, dataloader: DataLoader, time_major: bool, device: torch.device):
    """
    Returns (mse, mae, acc) where 'acc' matches the TF 'accuracy' definition:
    mean(abs(y_pred - y_true)) over all elements.
    """
    model.eval().to(device)
    sse = 0.0
    sae = 0.0
    n_elem = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        if time_major:
            x = x.transpose(0, 1)   # [B,T,D]
            y = y.transpose(0, 1)   # [B,T,D]
        y_hat = model(x)
        diff = y_hat - y
        sse += torch.sum(diff * diff).item()
        sae += torch.sum(torch.abs(diff)).item()
        n_elem += y.numel()
    mse = sse / max(1, n_elem)
    mae = sae / max(1, n_elem)
    acc = mae  # by design: TF script uses MAE and names it "accuracy"
    return mse, mae, acc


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
    Scan dirpath for files 'epoch=XXX-val_loss=YYY.ckpt' and return the one with min YYY.
    """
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
    """
    Returns (path, source) where source in {"best","scan","last",None}
    """
    # 1) Lightning's recorded best
    if getattr(ckpt_cb, "best_model_path", ""):
        return ckpt_cb.best_model_path, "best"
    # 2) Try scanning the directory for the smallest val_loss
    if getattr(ckpt_cb, "dirpath", ""):
        scanned = _scan_best_ckpt(ckpt_cb.dirpath)
        if scanned:
            return scanned, "scan"
    # 3) Fallback to last
    if getattr(ckpt_cb, "last_model_path", ""):
        return ckpt_cb.last_model_path, "last"
    return None, None


# ----------------------------
# Robust: load best weights into existing model (avoid re-instantiation mismatch)
# ----------------------------
def load_best_weights_into(model: pl.LightningModule, ckpt_path: str, map_location="cpu"):
    """
    Load the checkpoint 'state_dict' into the same model instance with strict=False.
    This avoids 'Unexpected key(s) in state_dict: ...' when minor library diffs occur.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        print("[WARN] Ignored unexpected keys:", unexpected)
    if missing:
        print("[WARN] Missing keys (left as init):", missing)
    return model


# ----------------------------
# Callback to mimic TF logging cadence (valid/test every --log epochs)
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
        train_mse, train_mae, train_acc = evaluate_loader_full(pl_module, self.train_loader, self.time_major, device)
        val_mse,   val_mae,   val_acc   = evaluate_loader_full(pl_module, self.valid_loader, self.time_major, device)
        test_mse,  test_mae,  test_acc  = evaluate_loader_full(pl_module, self.test_loader,  self.time_major, device)
        print(
            "Epochs {:03d}, train loss: {:0.2f}, train mae: {:0.2f}, train acc: {:0.2f}, "
            "valid loss: {:0.2f}, valid mae: {:0.2f}, valid acc: {:0.2f}, "
            "test loss: {:0.2f}, test mae: {:0.2f}, test acc: {:0.2f}".format(
                e, train_mse, train_mae, train_acc, val_mse, val_mae, val_acc, test_mse, test_mae, test_acc
            )
        )


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--model", default="spike_ltc", choices=["spike_ltc", "lstm"])
    parser.add_argument("--size", type=int, default=32, help="hidden units")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--inc", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=0)      # try 4~8 on Linux; Windows often 0/2
    parser.add_argument("--pin_memory", type=int, default=0)
    parser.add_argument("--time_major", type=int, default=1, help="1 -> dataloader returns [T,B,D] (TF-like)")
    parser.add_argument("--cpu_only", type=int, default=0, help="force CPU to mimic TF script")

    # Logging cadence (validate/print every N epochs, like TF log_period)
    parser.add_argument("--log", type=int, default=10)

    # LR & sparsity (no schedulers by default to match TF)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sparsity", type=float, default=0.0)

    # SpikeLTC knobs (defaults mirror TF LTCCell: ode_unfolds=6)
    parser.add_argument("--output_type", default="filtered", choices=["filtered", "spikes", "voltage"])
    parser.add_argument("--ode_unfolds", type=int, default=6)
    parser.add_argument("--use_adaptation", type=int, default=1)
    parser.add_argument("--tau_syn", type=float, default=2.0)
    parser.add_argument("--tau_adapt", type=float, default=20.0)
    parser.add_argument("--tau_out", type=float, default=2.0)
    parser.add_argument("--surrogate_slope", type=float, default=5.0)

    # LTC-style init & clamp (param names match your model)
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
    parser.add_argument("--fix_cm", type=str, default=None)     # e.g. "0.5" or "None"
    parser.add_argument("--fix_gleak", type=str, default=None)  # e.g. "1.0" or "None"
    parser.add_argument("--fix_vleak", type=str, default=None)  # e.g. "0.0" or "None"

    args = parser.parse_args()

    # Data
    tm = bool(args.time_major)
    train_loader, valid_loader, test_loader, feat_dim = build_cheetah_dataloaders(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        inc=args.inc,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        time_major=tm,
    )
    output_dim = feat_dim  # tf.layers.Dense(17) equivalent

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

    model = Seq2SeqLightning(
        model_type=args.model,
        input_dim=feat_dim,
        hidden_units=args.size,
        output_dim=output_dim,
        lr=args.lr,                      # 0.01 for (Spike)LTC, 0.001 for LSTM if None
        time_major=tm,
        sparsity=args.sparsity,
        spike_cfg=spike_cfg if args.model == "spike_ltc" else None,
        # LTC init/clamp (names aligned, always applied when present)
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
    ckpt_dir = os.path.join("tf_sessions", "cheetah", args.model)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_kwargs = dict(
        dirpath=ckpt_dir,
        filename="epoch={epoch:03d}-val_loss={val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,  # ensure at least one checkpoint exists
    )
    try:
        ckpt_cb = ModelCheckpoint(auto_insert_metric_name=False, **ckpt_kwargs)
    except TypeError:  # older Lightning
        ckpt_cb = ModelCheckpoint(**ckpt_kwargs)

    # CSV logger (create its folder ahead-of-time — fixes your FileNotFoundError on Windows)
    logger = CSVLogger(save_dir=os.path.abspath("logs"), name=f"cheetah_{args.model}")
    os.makedirs(logger.log_dir, exist_ok=True)  # <-- proactively create logs/.../version_x/

    # Periodic TF-like print of train/valid/test metrics
    tf_like_cb = PeriodicEvalPrinter(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        time_major=tm,
        period=max(1, args.log),
    )

    # Device selection: mimic TF CPU if requested
    if bool(args.cpu_only) or os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        accelerator = "cpu"
        devices = 1
    else:
        accelerator = "auto"
        devices = "auto"

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        log_every_n_steps=1,                        # per-step updates (loss on bar)
        check_val_every_n_epoch=max(1, args.log),   # TF-like validation cadence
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
    if not best_path:
        best_model = model
        best_epoch = -1
    else:
        load_best_weights_into(model, best_path, map_location="cpu")
        best_model = model
        best_epoch = _epoch_from_ckpt_path(best_path)

    device = torch.device("cuda" if (accelerator != "cpu" and torch.cuda.is_available()) else "cpu")
    train_mse, train_mae, train_acc = evaluate_loader_full(best_model, train_loader, tm, device)
    val_mse,   val_mae,   val_acc   = evaluate_loader_full(best_model, valid_loader, tm, device)
    test_mse,  test_mae,  test_acc  = evaluate_loader_full(best_model, test_loader,  tm, device)

    # Pretty epoch label (no more -01)
    epoch_label = f"{best_epoch:03d}" if best_epoch >= 0 else "N/A"
    print(
        f"Best epoch {epoch_label} "
        f"[source: {source or 'none'}], "
        f"train loss: {train_mse:.2f}, train mae: {train_mae:.2f}, train acc: {train_acc:.2f}, "
        f"valid loss: {val_mse:.2f}, valid mae: {val_mae:.2f}, valid acc: {val_acc:.2f}, "
        f"test loss: {test_mse:.2f}, test mae: {test_mae:.2f}, test acc: {test_acc:.2f}"
    )

    # CSV like TF (kept original columns to avoid breaking downstream tooling)
    results_dir = os.path.join("results", "cheetah")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{args.model}_{args.size}_{int(100*args.sparsity):02d}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w") as f:
            f.write("best epoch, train loss, train mae, valid loss, valid mae, test loss, test mae\n")
    with open(csv_path, "a") as f:
        f.write(f"{max(best_epoch, -1):08d}, {train_mse:.8f}, {train_mae:.8f}, "
                f"{val_mse:.8f}, {val_mae:.8f}, {test_mse:.8f}, {test_mae:.8f}\n")


if __name__ == "__main__":
    main()
