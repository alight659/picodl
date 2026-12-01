import numpy as np
from picodl.nn import NeuralNet


def _sd(param):
    # state/compute dtype, at least float32 (so float16 eps don't underflow)
    return np.promote_types(param.data.dtype, np.float32)


class Optimizer:
    def step(self, net: NeuralNet) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, lr: float = 0.01) -> None:
        self.lr = lr

    def step(self, net: NeuralNet) -> None:
        for param in net.params():
            if param.grad is not None:
                sd = _sd(param)
                param.data -= (self.lr * param.grad.astype(sd, copy=False)).astype(param.data.dtype)


class RMSprop(Optimizer):
    def __init__(self, lr: float = 0.001, decay: float = 0.9, eps: float = 1e-8) -> None:
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self.cache = {}

    def step(self, net: NeuralNet) -> None:
        for param in net.params():
            if param.grad is None:
                continue
            key = id(param)
            if key not in self.cache:
                self.cache[key] = np.zeros(param.data.shape, dtype=_sd(param))
            g = param.grad.astype(_sd(param), copy=False)
            self.cache[key] = self.decay * self.cache[key] + (1 - self.decay) * (g * g)
            upd = self.lr * g / (np.sqrt(self.cache[key]) + self.eps)
            param.data -= upd.astype(param.data.dtype)


class Adam(Optimizer):
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, net: NeuralNet) -> None:
        self.t += 1
        for param in net.params():
            if param.grad is None:
                continue
            key = id(param)
            if key not in self.m:
                self.m[key] = np.zeros(param.data.shape, dtype=_sd(param))
                self.v[key] = np.zeros(param.data.shape, dtype=_sd(param))
            m, v, g = self.m[key], self.v[key], param.grad.astype(_sd(param), copy=False)
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            bc1 = 1 - self.beta1 ** self.t
            bc2 = 1 - self.beta2 ** self.t
            denom = np.sqrt(v)
            denom /= np.sqrt(bc2)
            denom += self.eps
            upd = m / denom
            upd *= self.lr / bc1
            param.data -= upd.astype(param.data.dtype)


class AdamW(Optimizer):
    # Adam with decoupled weight decay (weight decay applied directly to param.data)
    def __init__(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, weight_decay: float = 0.01) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, net: NeuralNet) -> None:
        self.t += 1
        for param in net.params():
            if param.grad is None:
                continue
            key = id(param)
            if key not in self.m:
                self.m[key] = np.zeros(param.data.shape, dtype=_sd(param))
                self.v[key] = np.zeros(param.data.shape, dtype=_sd(param))
            param.data -= self.lr * self.weight_decay * param.data
            m, v, g = self.m[key], self.v[key], param.grad.astype(_sd(param), copy=False)
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            bc1 = 1 - self.beta1 ** self.t
            bc2 = 1 - self.beta2 ** self.t
            denom = np.sqrt(v)
            denom /= np.sqrt(bc2)
            denom += self.eps
            upd = m / denom
            upd *= self.lr / bc1
            param.data -= upd.astype(param.data.dtype)
