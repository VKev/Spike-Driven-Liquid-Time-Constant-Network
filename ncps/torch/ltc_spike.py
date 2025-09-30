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
from . import CfCCell, SpikeLTCCell
from .lstm import LSTMCell
from ncps.wirings.wirings_spike import WiringSpike, FullyConnectedSpike

class SpikeLTC(nn.Module):
    def __init__(
        self,
        input_size: int,
        units: Union[int, "ncps.wirings.Wiring", WiringSpike],  # int or a wiring-like object with .build/.units
        return_sequences: bool = True,
        batch_first: bool = True,
        **cell_kwargs,
    ):
        """
        A recurrent module wrapping SpikeLTCCell. Accepts either:
          - units: int -> builds fully connected wiring
          - units: ncps.wirings.Wiring or WiringSpike -> uses provided wiring
        """
        super().__init__()
        self.input_size = input_size
        self.return_sequences = return_sequences
        self.batch_first = batch_first

        wiring = None
        try:
            if ncps is not None and isinstance(units, int):
                wiring = ncps.wirings.FullyConnected(units)
                wiring.build(input_size)
            elif ncps is not None and isinstance(units, ncps.wirings.Wiring):  # type: ignore
                wiring = units
                if not wiring.is_built():
                    wiring.build(input_size)
        except Exception:
            wiring = None

        if wiring is None:
            if isinstance(units, int):
                wiring = FullyConnectedSpike(units)
                wiring.build(input_size)
            elif isinstance(units, WiringSpike):
                wiring = units
                if not wiring.is_built():
                    wiring.build(input_size)
            else:
                raise ValueError("units must be int, ncps.wirings.Wiring, or WiringSpike")

        self.cell = SpikeLTCCell(wiring=wiring, in_features=input_size, **cell_kwargs)
        self._wiring = wiring

    @property
    def state_size(self):
        return self._wiring.units

    @property
    def motor_size(self):
        return self._wiring.output_dim

    def forward(self, x: torch.Tensor, hx: Optional[dict] = None, timespans: Optional[torch.Tensor] = None):
        """
        x: [B, T, M] if batch_first else [T, B, M]
        timespans: optional [B, T] or [T] of elapsed time per step (seconds). If None, uses 1.0.
        Returns: (readout, state)
        """
        device = x.device
        is_batched = x.dim() == 3
        batch_dim = 0 if self.batch_first else 1
        seq_dim = 1 if self.batch_first else 0

        if not is_batched:
            x = x.unsqueeze(batch_dim)
            if timespans is not None:
                timespans = timespans.unsqueeze(batch_dim)

        B = x.size(batch_dim)
        T = x.size(seq_dim)
        state = hx
        outputs = []

        for t in range(T):
            xt = x[:, t] if self.batch_first else x[t]
            ts = 1.0 if timespans is None else (timespans[:, t] if self.batch_first else timespans[t])
            out, state = self.cell(xt, state, ts)
            if self.return_sequences:
                outputs.append(out)

        if self.return_sequences:
            stack_dim = 1 if self.batch_first else 0
            readout = torch.stack(outputs, dim=stack_dim)
        else:
            readout = out

        if not is_batched:
            readout = readout.squeeze(batch_dim)

        return readout, state