# train_spike_ltc.py
import torch
import torch.nn as nn
from collections import defaultdict

# Import the SpikeLTC wrapper (which internally uses SpikeLTCCell)
from ncps.torch.ltc_spike import SpikeLTC


def compute_step_grad_norms(model):
    """Return a dict: param_name -> grad_norm (float). Use 0.0 if grad is None."""
    norms = {}
    for name, p in model.named_parameters():
        # Strip "cell." prefix for readability
        nm = name[5:] if name.startswith("cell.") else name
        if p.grad is None:
            norms[nm] = 0.0
        else:
            norms[nm] = p.grad.norm().item()
    return norms


def train():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Model ----------------
    model = SpikeLTC(
        input_size=5,
        units=35,              # number of recurrent neurons
        return_sequences=True,
        batch_first=True,
        use_adaptation=True,   # to get grads on adapt_scale over time
        ode_unfolds=6,         # multi-substep → stronger temporal effect
        output_type="filtered",  # "spikes" | "filtered" | "voltage"
    ).to(device)
    model.train()

    # ---------------- Optimizer & Loss ----------------
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss(reduction="mean")

    # ---------------- Train Config ----------------
    epochs = 100
    steps_per_epoch = 10
    B, T, M = 4, 10, 5  # batch, time, features
    O = model.motor_size

    # Pre-generate a small synthetic dataset so targets stay consistent across epochs
    dataset_inputs = torch.randn(steps_per_epoch, B, T, M, device=device)
    target_sequences = torch.zeros(steps_per_epoch, B, T, O, device=device)

    for epoch in range(1, epochs + 1):
        epoch_loss_sum = 0.0

        # Accumulate per-param grad norms to average over the epoch
        grad_norm_sums = defaultdict(float)
        grad_norm_counts = defaultdict(int)

        for step in range(steps_per_epoch):
            sample_idx = step % steps_per_epoch
            x = dataset_inputs[sample_idx]
            target = target_sequences[sample_idx]
            y_pred, _ = model(x)               # [B,T,O]

            loss = criterion(y_pred, target)
            epoch_loss_sum += loss.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Record gradient norms for this step
            step_norms = compute_step_grad_norms(model)
            for name, g in step_norms.items():
                grad_norm_sums[name] += g
                grad_norm_counts[name] += 1

            optimizer.step()

        # Epoch averages
        avg_loss = epoch_loss_sum / steps_per_epoch

        print(f"\nEpoch {epoch}/{epochs} - avg_loss: {avg_loss:.6f}")
        print("Gradient check (epoch-avg grad norms):")
        # Print in consistent order
        for name, _ in model.named_parameters():
            nm = name[5:] if name.startswith("cell.") else name
            if grad_norm_counts[nm] > 0:
                avg_g = grad_norm_sums[nm] / grad_norm_counts[nm]
                print(f"{nm}: grad_norm = {avg_g:.6f}")
            else:
                print(f"{nm}: NO GRADIENT")

        print("----")


if __name__ == "__main__":
    train()
