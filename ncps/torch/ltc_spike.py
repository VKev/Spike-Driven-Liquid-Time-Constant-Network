# Copyright 2022 Mathias Lechner and Ramin Hasani
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import numpy as np
import torch
from torch import nn
from typing import Optional, Union
import ncps
from . import CfCCell, SpikingLTCCell
from .lstm import LSTMCell
from ncps.wirings.wirings import FullyConnected

# ============================================================================
# Spiking LTC RNN with Readout Layer
# ============================================================================
class SpikingLTC(nn.Module):
    """
    RNN wrapper for SpikingLTCCell with proper spike-to-rate readout.
    """
    
    def __init__(
        self,
        wiring,
        input_size=None,
        batch_first=True,
        return_sequences=True,
        readout_mode='spike_rate',  # 'spike_rate', 'membrane', or 'spike_count'
        **cell_kwargs
    ):
        super().__init__()
        
        self.batch_first = batch_first
        self.return_sequences = return_sequences
        self.readout_mode = readout_mode
        
        if input_size is not None:
            wiring.build(input_size)
            
        self.cell = SpikingLTCCell(wiring, in_features=input_size, **cell_kwargs)
        
        # Readout layer: maps hidden states to outputs
        output_dim = wiring.output_dim
        hidden_size = wiring.units
        
        # Use linear readout layer that accumulates spike information
        self.readout = nn.Linear(hidden_size, output_dim)
        
        # Initialize readout weights
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        
    def forward(self, x, dt=1.0):
        """
        Process sequence through spiking LTC.
        
        Args:
            x: (batch, time, features) if batch_first else (time, batch, features)
            dt: time step
            
        Returns:
            outputs: (batch, time, output_dim) or (batch, output_dim)
        """
        if not self.batch_first:
            x = x.transpose(0, 1)
            
        batch_size, time_steps, _ = x.shape
        
        # Initialize states
        states = self.cell.init_state(batch_size, device=x.device)
        
        outputs = []
        spike_accumulator = torch.zeros(batch_size, self.cell.state_size, device=x.device)
        
        for t in range(time_steps):
            out, states = self.cell(x[:, t], states, dt=dt)
            
            # Accumulate spikes for spike rate
            spike_accumulator += out['spikes']
            
            # Choose readout mode
            if self.readout_mode == 'spike_rate':
                # Use exponentially weighted spike trace
                readout_input = out['spikes_rec']
            elif self.readout_mode == 'membrane':
                # Use membrane potential
                readout_input = out['v_mem']
            elif self.readout_mode == 'spike_count':
                # Use accumulated spike count
                readout_input = spike_accumulator / (t + 1)
            else:
                readout_input = out['spikes']
            
            # Apply readout layer
            output = self.readout(readout_input)
            outputs.append(output)
            
        outputs = torch.stack(outputs, dim=1)  # (batch, time, output_dim)
        
        if not self.return_sequences:
            outputs = outputs[:, -1]
            
        if not self.batch_first and self.return_sequences:
            outputs = outputs.transpose(0, 1)
            
        return outputs
    
    def reset_spike_counters(self):
        """Reset spike counters"""
        self.cell.reset_spike_counters()
    
    def get_spike_stats(self):
        """Get spike statistics"""
        return self.cell.get_spike_stats()
    
    def check_gradient_flow(self, verbose=True):
        """Check gradient flow through the network."""
        grad_dict = {}
        total_norm = 0.0
        zero_grad_count = 0
        
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_mean = param.grad.mean().item()
                grad_std = param.grad.std().item()
                grad_max = param.grad.abs().max().item()
                grad_min = param.grad.abs().min().item()
                
                grad_dict[name] = {
                    'norm': grad_norm,
                    'mean': grad_mean,
                    'std': grad_std,
                    'max': grad_max,
                    'min': grad_min,
                    'shape': list(param.grad.shape)
                }
                
                total_norm += grad_norm ** 2
                
                if grad_norm < 1e-10:
                    zero_grad_count += 1
            else:
                grad_dict[name] = None
                zero_grad_count += 1
        
        total_norm = total_norm ** 0.5
        grad_dict['_total_norm'] = total_norm
        grad_dict['_zero_grad_count'] = zero_grad_count
        grad_dict['_total_params'] = len(list(self.parameters()))
        
        if verbose:
            print("\n" + "=" * 80)
            print("GRADIENT FLOW ANALYSIS")
            print("=" * 80)
            print(f"Total gradient norm: {total_norm:.6e}")
            print(f"Parameters with zero/no gradient: {zero_grad_count}/{grad_dict['_total_params']}")
            print("\nPer-parameter gradient norms:")
            print("-" * 80)
            print(f"{'Parameter Name':<50} {'Grad Norm':<15} {'Mean':<12} {'Std':<12}")
            print("-" * 80)
            
            sorted_params = sorted(
                [(k, v) for k, v in grad_dict.items() if k[0] != '_' and v is not None],
                key=lambda x: x[1]['norm'],
                reverse=True
            )
            
            for name, stats in sorted_params:
                print(f"{name:<50} {stats['norm']:<15.6e} {stats['mean']:<12.6e} {stats['std']:<12.6e}")
            
            no_grad_params = [k for k, v in grad_dict.items() if k[0] != '_' and v is None]
            if no_grad_params:
                print("\n" + "-" * 80)
                print("Parameters with NO gradients:")
                for name in no_grad_params:
                    print(f"  - {name}")
            
            small_grad_params = [
                (k, v) for k, v in grad_dict.items() 
                if k[0] != '_' and v is not None and v['norm'] < 1e-8
            ]
            if small_grad_params:
                print("\n" + "-" * 80)
                print("Parameters with VERY SMALL gradients (< 1e-8):")
                for name, stats in small_grad_params:
                    print(f"  - {name}: {stats['norm']:.6e}")
            
            print("=" * 80)
        
        return grad_dict