from typing import Sequence, Iterator
import numpy as np
from picodl.tensor import Tensor
from picodl.layers import Layer
from picodl.dtype import resolve_dtype


class NeuralNet:
    def __init__(self, layers: Sequence[Layer], dtype=None) -> None:
        self.layers = layers
        if dtype is not None:
            self.astype(dtype)

    @property
    def dtype(self):
        # dtype of the first parameter (None if the nn has none)
        for p in self.params():
            return p.data.dtype
        return None

    def astype(self, dtype) -> "NeuralNet":
        # Convert all params (and grads, BatchNorm running stats) in place
        dt = resolve_dtype(dtype)
        for layer in self.layers:
            for p in layer.params.values():
                p.data = p.data.astype(dt, copy=False)
                if p.grad is not None:
                    p.grad = p.grad.astype(dt, copy=False)
            for name in ("running_mean", "running_var"):
                if hasattr(layer, name):
                    setattr(layer, name, getattr(layer, name).astype(dt, copy=False))
        return self

    def forward(self, inputs: Tensor) -> Tensor:
        dt = self.dtype
        if dt is not None and isinstance(inputs, Tensor) and inputs.data.dtype != dt:
            inputs = inputs.astype(dt)  # keep activations in the nn's dtype
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def params(self) -> Iterator[Tensor]:
        for layer in self.layers:
            for param in layer.params.values():
                yield param

    def zero_grad(self) -> None:
        for param in self.params():
            param.zero_grad()

    def save(self, path: str) -> None:
        flat = {}
        for i, layer in enumerate(self.layers):
            for name, param in layer.params.items():
                flat[f"{i}_{name}"] = param.data
        with open(path, "wb") as f:
            np.savez(f, **flat)

    def load(self, path: str) -> None:
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            for name, param in layer.params.items():
                key = f"{i}_{name}"
                if key in data:
                    param.data = data[key].astype(param.data.dtype)  # keep this nn's dtype
                else:
                    raise KeyError(f"missing {key} in {path}, architecture mismatch")
