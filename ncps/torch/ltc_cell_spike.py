import math
import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from ncps.wirings.wirings_spike import WiringSpike


def surrogate_step(v_minus_vth: torch.Tensor, beta: float) -> torch.Tensor:
    # STE: hard forward, soft backward
    soft = torch.sigmoid(beta * v_minus_vth)
    hard = (v_minus_vth >= 0).to(v_minus_vth.dtype)
    return soft + (hard - soft).detach()


class SpikeLTCCell(nn.Module):
    """
    Spike-LTC cell (stabilized):
      - Input LayerNorm + bounded affine
      - LIF encoder with dt-scale matching taus
      - Conductance-based LTC with masked synapses
      - Bounded weights/traces to avoid explosions
    """

    def __init__(
        self,
        wiring: WiringSpike,
        in_features: Optional[int] = None,
        input_mapping: str = "affine",
        output_mapping: str = "affine",
        ode_unfolds: int = 6,
        epsilon: float = 1e-8,
        implicit_param_constraints: bool = True,
        # Recurrent population
        v_threshold: float = 0.2,
        v_reset: float = 0.0,
        tau_syn: float = 2.0,
        tau_adapt: float = 20.0,
        use_adaptation: bool = False,
        # Surrogate
        surrogate_slope: float = 5.0,
        # Output filter
        output_type: str = "spikes",  # {"spikes","filtered","voltage"}
        tau_out: float = 2.0,
        # Encoder (LIF)
        enc_tau: float = 2.0,
        enc_vth: float = 1.0,
        enc_vreset: float = 0.0,
        enc_gain: float = 1.0,
        enc_tref: float = 0.0,
        # Stabilizers
        dt_scale: float = 0.02,     # << key: makes dt compatible with taus
        w_max: float = 3.0,         # clamp conductances
        sens_w_max: float = 3.0,
        trace_clip: float = 1.0,    # clamp traces to [0, trace_clip]
        use_input_layernorm: bool = True,
        input_scale: float = 0.1,   # bound |input_w|, |input_b| <= input_scale via tanh
        output_scale: float = 1.0,  # optional bound for output_w
    ):
        super().__init__()

        # Wiring
        if in_features is not None:
            wiring.build(in_features)
        if not wiring.is_built():
            raise ValueError("Wiring error! Unknown number of input features.")
        self._wiring = wiring

        # Config
        self._ode_unfolds = int(max(1, ode_unfolds))
        self._epsilon = float(epsilon)
        self._input_mapping = input_mapping
        self._output_mapping = output_mapping
        self._surrogate_slope = float(surrogate_slope)
        self._use_adapt = bool(use_adaptation)
        self._tau_syn = float(tau_syn)
        self._tau_adapt = float(tau_adapt)
        self._tau_out = float(tau_out)
        self._output_type = output_type

        self._enc_tau = float(enc_tau)
        self._enc_vth = float(enc_vth)
        self._enc_vreset = float(enc_vreset)
        self._enc_gain = float(enc_gain)
        self._enc_tref = float(enc_tref)

        self._dt_scale = float(dt_scale)
        self._w_max = float(w_max)
        self._sens_w_max = float(sens_w_max)
        self._trace_clip = float(trace_clip)
        self._input_scale = float(input_scale)
        self._output_scale = float(output_scale)

        self.make_positive_fn = nn.Softplus() if implicit_param_constraints else nn.Identity()

        N = wiring.units
        M = wiring.input_dim
        O = wiring.output_dim
        self.N, self.M, self.O = N, M, O

        # Optional input norm (stabilizes feature scale)
        self.in_norm = nn.LayerNorm(M, elementwise_affine=False) if use_input_layernorm else nn.Identity()

        # ---- Per-neuron params ----
        self.cm = nn.Parameter(torch.rand(N) * 0.2 + 0.5)
        self.gleak = nn.Parameter(torch.rand(N) * 0.5 + 0.05)
        self.vleak = nn.Parameter(torch.zeros(N))
        self.v_threshold = nn.Parameter(torch.full((N,), float(v_threshold)))
        self.v_reset = nn.Parameter(torch.full((N,), float(v_reset)))
        self.adapt_scale = nn.Parameter(torch.full((N,), 0.05))

        # ---- Recurrent synapses ----
        mask_rec = torch.tensor(np.abs(self._wiring.adjacency_matrix), dtype=torch.float32)
        self.register_buffer("mask_rec", mask_rec)
        self.w_rec = nn.Parameter(torch.rand(N, N) * 0.5 + 0.2)  # raw; we clamp in forward
        self.erev_rec = nn.Parameter(torch.tensor(self._wiring.erev_initializer(), dtype=torch.float32))

        # ---- Sensory synapses ----
        mask_sens = torch.tensor(np.abs(self._wiring.sensory_adjacency_matrix), dtype=torch.float32)
        self.register_buffer("mask_sens", mask_sens)
        self.w_sens = nn.Parameter(torch.rand(M, N) * 0.5 + 0.2)  # raw
        self.erev_sens = nn.Parameter(torch.tensor(self._wiring.sensory_erev_initializer(), dtype=torch.float32))

        # ---- Bounded input/output mappings (keep param names for your logger) ----
        self.input_w = nn.Parameter(torch.zeros(M))     # effective = input_scale * tanh(input_w)
        self.input_b = nn.Parameter(torch.zeros(M))     # effective = input_scale * tanh(input_b)
        self.output_w = nn.Parameter(torch.zeros(O))    # effective = output_scale * tanh(output_w)
        self.output_b = nn.Parameter(torch.zeros(O))

    @property
    def state_size(self) -> int: return self.N
    @property
    def sensory_size(self) -> int: return self.M
    @property
    def motor_size(self) -> int: return self.O

    @torch.no_grad()
    def init_state(self, batch_size: int, device=None, dtype=None):
        device = device or next(self.parameters()).device
        dtype = dtype or next(self.parameters()).dtype
        zerosN = lambda: torch.zeros(batch_size, self.N, device=device, dtype=dtype)
        zerosM = lambda: torch.zeros(batch_size, self.M, device=device, dtype=dtype)
        zerosO = lambda: torch.zeros(batch_size, self.O, device=device, dtype=dtype)
        return {"v": zerosN(), "r_rec": zerosN(), "r_sens": zerosM(), "a": zerosN(),
                "y": zerosO(), "v_enc": zerosM(), "ref_enc": zerosM()}

    @staticmethod
    def _clamp_preserve_grad(value: torch.Tensor, min_value: Optional[float] = None,
                             max_value: Optional[float] = None) -> torch.Tensor:
        """Straight-through clamp that keeps forward clipping but preserves gradients."""
        if min_value is None and max_value is None:
            return value
        lower = -float('inf') if min_value is None else min_value
        upper = float('inf') if max_value is None else max_value
        clipped = torch.clamp(value, min=lower, max=upper)
        return value + (clipped - value).detach()

    def _bounded_input_affine(self, x: torch.Tensor) -> torch.Tensor:
        if self._input_mapping == "affine":
            gain = 1.0 + self._input_scale * torch.tanh(self.input_w)
            bias = self._input_scale * torch.tanh(self.input_b)
            return x * gain + bias
        elif self._input_mapping == "linear":
            gain = 1.0 + self._input_scale * torch.tanh(self.input_w)
            return x * gain
        else:
            return x

    def _bounded_output_affine(self, y: torch.Tensor) -> torch.Tensor:
        if self._output_mapping == "affine":
            gain = 1.0 + self._output_scale * torch.tanh(self.output_w)
            b = self.output_b  # bias can stay unconstrained
            return y * gain + b
        elif self._output_mapping == "linear":
            gain = 1.0 + self._output_scale * torch.tanh(self.output_w)
            return y * gain
        else:
            return y

    def _compute_alphas(self, elapsed_time, device):
        # Effective dt matches taus; fixes dt/tau blow-up
        if isinstance(elapsed_time, torch.Tensor):
            dt = (elapsed_time.reshape(-1, 1).to(device=device, dtype=torch.float32) * self._dt_scale) / self._ode_unfolds
        else:
            dt = torch.full((1, 1), (float(elapsed_time) * self._dt_scale) / self._ode_unfolds,
                            device=device, dtype=torch.float32)

        alpha_s = torch.exp(-dt / max(self._tau_syn, 1e-8))
        alpha_a = torch.exp(-dt / max(self._tau_adapt, 1e-8)) if self._use_adapt else torch.zeros_like(dt)
        alpha_y = torch.exp(-dt / max(self._tau_out, 1e-8)) if self._output_type == "filtered" else torch.zeros_like(dt)

        cm_pos = self.make_positive_fn(self.cm).unsqueeze(0)
        cm_t = cm_pos / torch.clamp(dt, min=1e-8)
        return alpha_s, alpha_a, alpha_y, cm_t, dt

    def _lif_encode_inputs(self, x_cont: torch.Tensor, v_enc: torch.Tensor,
                           ref_enc: torch.Tensor, dt: torch.Tensor):
        B, M = x_cont.shape
        dtBM = dt.expand(B, 1).repeat(1, M)
        # refractory
        ref_next = torch.clamp(ref_enc - dtBM, min=0.0)
        not_ref = (ref_next <= 0.0).to(x_cont.dtype)
        # LIF
        dv = (dtBM / max(self._enc_tau, 1e-8)) * (-v_enc + self._enc_gain * x_cont)
        v_next = v_enc + dv * not_ref
        # spike & soft reset
        v_minus = v_next - self._enc_vth
        s_in_soft = torch.sigmoid(self._surrogate_slope * v_minus) * not_ref
        s_in = surrogate_step(v_minus, beta=self._surrogate_slope) * not_ref
        v_next = (1.0 - s_in) * v_next + s_in * self._enc_vreset
        if self._enc_tref > 0.0:
            ref_next = (1.0 - s_in) * ref_next + s_in * self._enc_tref
        return s_in, s_in_soft, v_next, ref_next

    def forward(self, inputs: torch.Tensor, state: Optional[dict] = None, elapsed_time=1.0):
        device = inputs.device
        B = inputs.shape[0]
        if state is None:
            state = self.init_state(B, device=device, dtype=inputs.dtype)

        v, r_rec, r_sens, a, y = state["v"], state["r_rec"], state["r_sens"], state["a"], state["y"]
        v_enc, ref_enc = state["v_enc"], state["ref_enc"]

        # stabilize inputs
        x_cont = self.in_norm(inputs)
        x_cont = self._bounded_input_affine(x_cont)

        alpha_s, alpha_a, alpha_y, cm_t, dt = self._compute_alphas(elapsed_time, device)

        gleak_pos = self.make_positive_fn(self.gleak).unsqueeze(0)

        # bounded synapses
        Wrec_pos = torch.clamp(self.make_positive_fn(self.w_rec), max=self._w_max) * self.mask_rec
        Wsens_pos = torch.clamp(self.make_positive_fn(self.w_sens), max=self._sens_w_max) * self.mask_sens
        WrecE = Wrec_pos * self.erev_rec
        WsensE = Wsens_pos * self.erev_sens

        v_thr = self.v_threshold.unsqueeze(0)
        v_rst = self.v_reset.unsqueeze(0)

        # inner ODE unfolds
        for _ in range(self._ode_unfolds):
            # 1) encode inputs
            s_in, s_in_soft, v_enc, ref_enc = self._lif_encode_inputs(x_cont, v_enc, ref_enc, dt)

            # 2) update sensory trace (clipped)
            r_sens = self._clamp_preserve_grad(alpha_s * r_sens + s_in_soft, 0.0, self._trace_clip)

            # 3) sensory conductances
            cond_sens = r_sens.unsqueeze(-1) * Wsens_pos.unsqueeze(0)         # [B,M,N]
            den_sens = cond_sens.sum(dim=1)                                   # [B,N]
            num_sens = (cond_sens * WsensE.unsqueeze(0)).sum(dim=1)           # [B,N]

            # 4) recurrent conductances
            cond_rec = r_rec.unsqueeze(-1) * Wrec_pos.unsqueeze(0)            # [B,N,N]
            den_rec = cond_rec.sum(dim=1)                                     # [B,N]
            num_rec = (cond_rec * WrecE.unsqueeze(0)).sum(dim=1)              # [B,N]

            # 5) membrane update
            vleak_term = gleak_pos * self.vleak.unsqueeze(0)
            adapt_term = (a * self.adapt_scale.unsqueeze(0)) if self._use_adapt else 0.0

            numerator = cm_t * v + vleak_term + num_rec + num_sens - adapt_term
            denominator = cm_t + gleak_pos + den_rec + den_sens + self._epsilon
            v_tilde = numerator / denominator

            # 6) spike
            v_minus = v_tilde - v_thr
            s_soft = torch.sigmoid(self._surrogate_slope * v_minus)
            s = surrogate_step(v_minus, beta=self._surrogate_slope)

            # 7) soft reset
            v = (1.0 - s) * v_tilde + s * v_rst

            # 8) recurrent trace (clipped)
            r_rec = self._clamp_preserve_grad(alpha_s * r_rec + s_soft, 0.0, self._trace_clip)

            # 9) adaptation
            if self._use_adapt:
                a = alpha_a * a + self.adapt_scale.unsqueeze(0) * s

            # 10) filtered output if needed
            if self._output_type == "filtered":
                y = alpha_y * y + s[:, : self.motor_size]

        # select output
        if self._output_type == "spikes":
            out = s[:, : self.motor_size]
        elif self._output_type == "filtered":
            out = y
        else:  # "voltage"
            out = v[:, : self.motor_size]

        out = self._bounded_output_affine(out)

        next_state = {"v": v, "r_rec": r_rec, "r_sens": r_sens, "a": a, "y": y,
                      "v_enc": v_enc, "ref_enc": ref_enc}
        return out, next_state
