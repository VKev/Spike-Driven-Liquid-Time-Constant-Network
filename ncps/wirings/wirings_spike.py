

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple

############################################
# Wiring (self-contained fallback so file works without ncps)
############################################

class WiringSpike:
    def __init__(self, units: int):
        self.units = units
        self.adjacency_matrix = np.zeros([units, units], dtype=np.int32)
        self.sensory_adjacency_matrix = None
        self.input_dim = None
        self.output_dim = None

    def is_built(self):
        return self.input_dim is not None

    def build(self, input_dim: int):
        if self.input_dim is not None and self.input_dim != input_dim:
            raise ValueError(
                f"Conflicting input dimensions: set_input_dim() was {self.input_dim} but actual input has dimension {input_dim}"
            )
        if self.input_dim is None:
            self.set_input_dim(input_dim)

    def set_input_dim(self, input_dim: int):
        self.input_dim = input_dim
        self.sensory_adjacency_matrix = np.zeros([input_dim, self.units], dtype=np.int32)

    def set_output_dim(self, output_dim: int):
        self.output_dim = output_dim

    def erev_initializer(self, shape=None, dtype=None):
        # by default use polarity matrix (+1 for excit, -1 for inhib)
        return np.copy(self.adjacency_matrix)

    def sensory_erev_initializer(self, shape=None, dtype=None):
        return np.copy(self.sensory_adjacency_matrix)

    def add_synapse(self, src: int, dest: int, polarity: int):
        if src < 0 or src >= self.units:
            raise ValueError(f"Cannot add synapse from {src} in {self.units}-unit cell")
        if dest < 0 or dest >= self.units:
            raise ValueError(f"Cannot add synapse to {dest} in {self.units}-unit cell")
        if polarity not in (-1, 1):
            raise ValueError("Polarity must be -1 or +1")
        self.adjacency_matrix[src, dest] = polarity

    def add_sensory_synapse(self, src: int, dest: int, polarity: int):
        if not self.is_built():
            raise ValueError("Call build(input_dim) before adding sensory synapses")
        if src < 0 or src >= self.input_dim:
            raise ValueError(f"Sensory src {src} out of range [0,{self.input_dim})")
        if dest < 0 or dest >= self.units:
            raise ValueError(f"Dest {dest} out of range [0,{self.units})")
        if polarity not in (-1, 1):
            raise ValueError("Polarity must be -1 or +1")
        self.sensory_adjacency_matrix[src, dest] = polarity


class FullyConnectedSpike(WiringSpike):
    def __init__(self, units: int, output_dim: Optional[int] = None, erev_init_seed: int = 1111, self_connections: bool = True):
        super().__init__(units)
        if output_dim is None:
            output_dim = units
        self.self_connections = self_connections
        self.set_output_dim(output_dim)
        self._rng = np.random.default_rng(erev_init_seed)
        # Dense recurrent graph (directed)
        for src in range(self.units):
            for dest in range(self.units):
                if src == dest and not self_connections:
                    continue
                polarity = self._rng.choice([-1, 1, 1])  # ~2/3 excitatory
                self.add_synapse(src, dest, polarity)

    def build(self, input_shape: int):
        super().build(input_shape)
        # Dense sensory fan-in
        for src in range(self.input_dim):
            for dest in range(self.units):
                polarity = self._rng.choice([-1, 1, 1])
                self.add_sensory_synapse(src, dest, polarity)


