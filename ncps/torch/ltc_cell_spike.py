# Copyright 2022 Mathias Lechner and Ramin Hasani
# Modifications (Spike-LTC SNN conversion) 2025 by ChatGPT (MIT-compatible addition)
#
# Original licensed under the Apache License, Version 2.0
# https://www.apache.org/licenses/LICENSE-2.0

import math
from typing import Optional, Tuple, Dict, Union

import torch
import torch.nn as nn
import numpy as np


# -----------------------------
# Utilities: surrogate spike + helpers
# -----------------------------
class SurrogateHeaviside(torch.autograd.Function):
    """
    Heaviside with smooth surrogate gradient:
      forward: H(x)
      backward: d/dx ~ slope * sigmoid(slope*x) * (1 - sigmoid(slope*x))
    """

    @staticmethod
    def forward(ctx, x, slope: float):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        s = ctx.slope
        # fast-sigmoid surrogate derivative
        sig = torch.sigmoid(s * x)
        grad = s * sig * (1.0 - sig)
        return grad_output * grad, None


def spike_fn(x: torch.Tensor, slope: float) -> torch.Tensor:
    return SurrogateHeaviside.apply(x, slope)


class SpikeFunction(torch.autograd.Function):
    """
    Heaviside step function with surrogate gradient for backpropagation.
    Forward: spike = 1 if v >= threshold else 0
    Backward: gradient approximated by fast sigmoid
    """
    @staticmethod
    def forward(ctx, v_mem, v_th, surrogate_scale):
        if not isinstance(v_th, torch.Tensor):
            v_th = torch.tensor(v_th, device=v_mem.device, dtype=v_mem.dtype)
        ctx.save_for_backward(v_mem, v_th)
        ctx.surrogate_scale = surrogate_scale
        spikes = (v_mem >= v_th).float()
        return spikes
    
    @staticmethod
    def backward(ctx, grad_output):
        v_mem, v_th = ctx.saved_tensors
        scale = ctx.surrogate_scale
        diff = v_mem - v_th
        sigma = torch.sigmoid(scale * diff)
        grad = scale * sigma * (1.0 - sigma)
        return grad_output * grad, None, None


def spike_function(v_mem, v_th, surrogate_scale=10.0):
    """Apply spike function with surrogate gradient"""
    return SpikeFunction.apply(v_mem, v_th, surrogate_scale)


# ============================================================================
# LIF Sensory Encoder (converts inputs to spikes via rate coding)
# ============================================================================
class LIFSensoryEncoder(nn.Module):
    """
    Leaky Integrate-and-Fire neurons for sensory input encoding.
    Converts continuous inputs to spike trains via rate coding.
    """
    def __init__(self, input_dim, tau_mem=20.0, v_th=1.0, v_reset=0.0, surrogate_scale=10.0):
        super().__init__()
        self.input_dim = input_dim
        self.tau_mem = tau_mem
        self.v_th = v_th
        self.v_reset = v_reset
        self.surrogate_scale = surrogate_scale
        
    def forward(self, inputs, v_mem, dt=1.0):
        """
        Args:
            inputs: (batch, input_dim) - continuous input currents
            v_mem: (batch, input_dim) - membrane potentials
            dt: time step
        Returns:
            spikes: (batch, input_dim) - binary spikes
            v_mem_new: (batch, input_dim) - updated membrane potentials
        """
        # Leaky integration with stronger input coupling
        decay = torch.exp(torch.tensor(-dt / self.tau_mem))
        v_mem = decay * v_mem + (1 - decay) * inputs * 2.0
        
        # Generate spikes
        spikes = spike_function(v_mem, self.v_th, self.surrogate_scale)
        
        # Reset membrane potential where spikes occurred
        v_mem = v_mem * (1.0 - spikes) + self.v_reset * spikes
        
        return spikes, v_mem


# ============================================================================
# Spiking LTC Cell
# ============================================================================
class SpikingLTCCell(nn.Module):
    """
    Spiking Liquid Time-Constant Cell with proper readout.
    """
    
    def __init__(
        self,
        wiring,
        in_features=None,
        input_mapping="affine",
        output_mapping="affine",
        ode_unfolds=6,
        epsilon=1e-8,
        # Spiking parameters
        v_threshold=0.5,
        v_reset=0.0,
        v_leak=0.0,
        tau_mem=10.0,
        surrogate_scale=10.0,
        # Sensory LIF parameters
        tau_sensory=10.0,
        sensory_v_th=0.5,
        # Current mixing parameter
        alpha_current=0.3,
        # Voltage scaling
        voltage_scale=2.0,
    ):
        super().__init__()
        
        if in_features is not None:
            wiring.build(in_features)
        if not wiring.is_built():
            raise ValueError("Wiring must be built with input dimension")
            
        self.wiring = wiring
        self.input_mapping = input_mapping
        self.output_mapping = output_mapping
        self.ode_unfolds = ode_unfolds
        self.epsilon = epsilon
        
        # Spiking params
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.v_leak = v_leak
        self.tau_mem = tau_mem
        self.surrogate_scale = surrogate_scale
        self.alpha_current = alpha_current
        self.voltage_scale = voltage_scale
        
        # Dimensions
        self.state_size = wiring.units
        self.sensory_size = wiring.input_dim
        self.motor_size = wiring.output_dim
        
        # LIF sensory encoder
        self.sensory_encoder = LIFSensoryEncoder(
            self.sensory_size,
            tau_mem=tau_sensory,
            v_th=sensory_v_th,
            v_reset=0.0,
            surrogate_scale=surrogate_scale
        )
        
        # Spike counters (for analysis, not trainable)
        self.register_buffer('sensory_spike_count', torch.zeros(self.sensory_size))
        self.register_buffer('hidden_spike_count', torch.zeros(self.state_size))
        self.register_buffer('total_steps', torch.tensor(0))
        
        # Initialize parameters
        self._init_parameters()
        
    def _init_parameters(self):
        """Initialize LTC parameters"""
        U = self.state_size
        S = self.sensory_size
        
        # LTC conductance parameters
        self.gleak = nn.Parameter(torch.rand(U) * 0.3 + 0.2)
        self.vleak = nn.Parameter(torch.randn(U) * 0.3)
        self.cm = nn.Parameter(torch.rand(U) * 0.2 + 0.3)
        
        # Recurrent synapse parameters
        self.w = nn.Parameter(torch.rand(U, U) * 0.8 + 0.5)
        self.sigma = nn.Parameter(torch.rand(U, U) * 6.0 + 4.0)
        self.mu = nn.Parameter(torch.rand(U, U) * 0.4 + 0.2)
        
        # Sensory synapse parameters
        self.sensory_w = nn.Parameter(torch.rand(S, U) * 1.0 + 0.8)
        self.sensory_sigma = nn.Parameter(torch.rand(S, U) * 6.0 + 4.0)
        self.sensory_mu = nn.Parameter(torch.rand(S, U) * 0.4 + 0.2)
        
        # Reversal potentials
        erev = torch.tensor(self.wiring.adjacency_matrix, dtype=torch.float32)
        self.register_buffer('erev', erev)
        
        sensory_erev = torch.tensor(self.wiring.sensory_adjacency_matrix, dtype=torch.float32)
        self.register_buffer('sensory_erev', sensory_erev)
        
        # Sparsity masks
        sparsity = torch.abs(erev) > 0
        self.register_buffer('sparsity_mask', sparsity.float())
        
        sensory_sparsity = torch.abs(sensory_erev) > 0
        self.register_buffer('sensory_sparsity_mask', sensory_sparsity.float())
        
        # Input mappings
        if self.input_mapping in ["affine", "linear"]:
            self.input_w = nn.Parameter(torch.ones(S) * 1.5)
        if self.input_mapping == "affine":
            self.input_b = nn.Parameter(torch.zeros(S))
    
    def _map_inputs(self, x):
        """Apply input mapping"""
        if self.input_mapping in ["affine", "linear"]:
            x = x * self.input_w
        if self.input_mapping == "affine":
            x = x + self.input_b
        return x
    
    def _sigmoid_gate(self, x, mu, sigma):
        """Sigmoid gating function for synapses"""
        x = x.unsqueeze(-1)
        return torch.sigmoid(sigma * (x - mu))
    
    def reset_spike_counters(self):
        """Reset spike counters for new tracking period"""
        self.sensory_spike_count.zero_()
        self.hidden_spike_count.zero_()
        self.total_steps.zero_()
    
    def get_spike_stats(self):
        """Get spike statistics"""
        if self.total_steps.item() == 0:
            return {
                'sensory_spikes': self.sensory_spike_count.tolist(),
                'hidden_spikes': self.hidden_spike_count.tolist(),
                'total_sensory': 0,
                'total_hidden': 0,
                'steps': 0,
                'sensory_rate': 0.0,
                'hidden_rate': 0.0
            }
        
        steps = self.total_steps.item()
        return {
            'sensory_spikes': self.sensory_spike_count.tolist(),
            'hidden_spikes': self.hidden_spike_count.tolist(),
            'total_sensory': self.sensory_spike_count.sum().item(),
            'total_hidden': self.hidden_spike_count.sum().item(),
            'steps': steps,
            'sensory_rate': self.sensory_spike_count.sum().item() / (steps * self.sensory_size),
            'hidden_rate': self.hidden_spike_count.sum().item() / (steps * self.state_size)
        }
    
    def forward(self, inputs, states, dt=1.0):
        """
        Forward pass through spiking LTC cell.
        
        Args:
            inputs: (batch, sensory_size) - continuous input
            states: tuple of (v, v_mem, v_sensory, spikes_rec)
            dt: time step
            
        Returns:
            output: dict with 'spikes', 'v_mem', and 'spikes_rec'
            new_states: updated states tuple
        """
        v, v_mem, v_sensory, spikes_rec = states
        batch_size = inputs.shape[0]
        
        # 1. Apply input mapping
        x = self._map_inputs(inputs)
        
        # 2. Encode inputs to spikes via LIF sensory neurons
        sensory_spikes, v_sensory = self.sensory_encoder(x, v_sensory, dt)
        
        # Track sensory spikes
        if not self.training:
            self.sensory_spike_count += sensory_spikes.sum(dim=0).detach()
        
        # 3. Compute sensory synaptic conductances
        sensory_g = torch.relu(self.sensory_w) * self._sigmoid_gate(
            sensory_spikes, self.sensory_mu, self.sensory_sigma
        )
        sensory_g = sensory_g * self.sensory_sparsity_mask
        
        sensory_numerator = torch.sum(sensory_g * self.sensory_erev, dim=1)
        sensory_denominator = torch.sum(sensory_g, dim=1)
        
        # 4. LTC ODE Integration
        v_new = v
        dt_sub = dt / self.ode_unfolds
        
        for _ in range(self.ode_unfolds):
            # Compute recurrent synaptic conductances
            recurrent_g = torch.relu(self.w) * self._sigmoid_gate(
                spikes_rec, self.mu, self.sigma
            )
            recurrent_g = recurrent_g * self.sparsity_mask
            
            rec_numerator = torch.sum(recurrent_g * self.erev, dim=1)
            rec_denominator = torch.sum(recurrent_g, dim=1)
            
            # Synaptic current
            I_syn = rec_numerator + sensory_numerator
            
            # Total current
            I_total = self.alpha_current * v_new + (1 - self.alpha_current) * I_syn
            
            # LTC ODE
            gleak = torch.relu(self.gleak)
            cm = torch.relu(self.cm)
            cm_t = cm / (dt_sub + self.epsilon)
            
            numerator = cm_t * v_new + gleak * self.vleak + I_total
            denominator = cm_t + gleak + rec_denominator + sensory_denominator + self.epsilon
            
            v_new = numerator / denominator
        
        # 5. Scale LTC voltage
        v_scaled = torch.tanh(v_new) * self.voltage_scale
        
        # 6. Update spiking membrane potential
        decay = torch.exp(torch.tensor(-dt / self.tau_mem))
        tonic_bias = 0.1
        v_mem = decay * v_mem + (1 - decay) * (v_scaled + tonic_bias)
        
        # 7. Generate spikes
        spikes = spike_function(v_mem, self.v_threshold, self.surrogate_scale)
        
        # Track hidden spikes
        if not self.training:
            self.hidden_spike_count += spikes.sum(dim=0).detach()
            self.total_steps += 1
        
        # 8. Reset membrane potential
        v_mem = v_mem * (1.0 - spikes) + self.v_reset * spikes
        
        # 9. Update spike trace
        tau_trace = 15.0
        decay_trace = torch.exp(torch.tensor(-dt / tau_trace))
        spikes_rec = decay_trace * spikes_rec + spikes
        
        # 10. Return outputs (spikes, membrane potential, and spike trace for readout)
        output = {
            'spikes': spikes,
            'v_mem': v_mem,
            'spikes_rec': spikes_rec
        }
        
        new_states = (v_new, v_mem, v_sensory, spikes_rec)
        
        return output, new_states
    
    def init_state(self, batch_size, device=None):
        """Initialize states"""
        if device is None:
            device = self.gleak.device
        
        v = torch.randn(batch_size, self.state_size, device=device) * 0.1
        v_mem = torch.rand(batch_size, self.state_size, device=device) * 0.2
        v_sensory = torch.rand(batch_size, self.sensory_size, device=device) * 0.2
        spikes_rec = torch.zeros(batch_size, self.state_size, device=device)
        
        return (v, v_mem, v_sensory, spikes_rec)