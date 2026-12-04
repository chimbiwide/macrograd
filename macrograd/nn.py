from __future__ import annotations

import random
from collections.abc import Sequence
from math import cos, pi
from typing import Literal, cast

from macrograd.engine import Value

type Activation = Literal["tanh", "relu"]


def softmax(logits: list[Value]) -> list[Value]:
    counts = [logit.exp() for logit in logits]
    denom = sum(counts)
    out = [c / denom for c in counts]
    return out


def cross_entropy(logits: list[Value], target: int) -> Value:
    m = max(logit.data for logit in logits)
    exps = [(logit - m).exp() for logit in logits]
    lse = sum(exps, start=Value(0.0)).log() + m
    return lse - logits[target]


def batch_cross_entropy(batch_logits: list[list[Value]], targets: list[int]) -> Value:
    losses = [cross_entropy(z, t) for z, t in zip(batch_logits, targets)]
    return sum(losses, start=Value(0.0)) * (1 / len(losses))


# emulate cosin decay for generating the learning rate
def cos_decay(step: int, total_steps: int) -> float:
    step = min(step, total_steps)
    return 0.5 * (1 + cos(pi * step / total_steps))


class Module:
    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0

    def parameters(self) -> list[Value]:
        return []


class Neuron(Module):
    # nin -> number of inputs
    # act -> activation fucntion to be used
    def __init__(
        self,
        nin: int,
        act: Activation,
        nonlin: bool = True,
    ):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.act = act
        self.nonlin = nonlin

    def __call__(self, x: list[Value]) -> Value:
        # w * x + b
        result = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.nonlin:
            if self.act == "tanh":
                return result.tanh()
            elif self.act == "relu":
                return result.relu()
        else:
            return result

    def parameters(self) -> list[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"{self.act if self.nonlin else 'Linear'} Neuron({len(self.w)})"


class Layer(Module):
    # nin -> number of inputs
    # nout -> number of outputs
    # act -> type of activation function (tanh and relu)
    def __init__(self, nin: int, nout: int, act: Activation, **kwargs):
        self.act = act
        self.neurons = [Neuron(nin, act, **kwargs) for _ in range(nout)]

    def __call__(self, x) -> Value | list[Value]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> list[Value]:
        params = []
        for neuron in self.neurons:
            ps = neuron.parameters()
            params.extend(ps)
        return params

    def __repr__(self) -> str:
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    # nin -> number of inputs
    # nouts -> the MLP structure
    def __init__(
        self, nin: int, nouts: list[int], acts: Activation | Sequence[Activation]
    ):
        layer_acts: list[Activation]
        if isinstance(acts, str):
            layer_acts = [cast(Activation, acts)] * len(nouts)
        elif len(acts) != len(nouts):
            raise ValueError(f"got {len(acts)} activations for {len(nouts)} layers")
        else:
            layer_acts = list(acts)

        sz = [nin] + nouts
        self.layers = [
            Layer(sz[i], sz[i + 1], layer_acts[i], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x) -> Value | list[Value]:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        return [n for layer in self.layers for n in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
