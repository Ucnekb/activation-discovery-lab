"""A small, closed symbolic grammar with no evaluation of arbitrary code."""
from dataclasses import dataclass
import json
import random

import torch
from torch import Tensor, nn

UNARY = ("identity", "neg", "tanh", "sigmoid", "relu", "sin")
BINARY = ("add", "mul", "max")


@dataclass(frozen=True)
class Expression:
    """A binary composition of two unary transforms of the input."""
    left: str
    right: str
    op: str

    def __post_init__(self):
        if self.left not in UNARY or self.right not in UNARY or self.op not in BINARY:
            raise ValueError("Expression contains an unknown operator")

    def __str__(self):
        return f"{self.op}({self.left}(x), {self.right}(x))"

    def to_json(self):
        return json.dumps({"left": self.left, "right": self.right, "op": self.op})

    @classmethod
    def from_json(cls, value):
        data = json.loads(value)
        if not isinstance(data, dict) or set(data) != {"left", "right", "op"}:
            raise ValueError("Invalid expression schema")
        return cls(**data)

    def tree(self):
        from .expressions import Node
        def transform(name):
            x = Node("x")
            if name == "identity":
                return x
            if name == "neg":
                return Node("sub", (Node("const", value=0.0), x))
            return Node(name, (x,))
        return Node(self.op, (transform(self.left), transform(self.right)))

    def apply(self, x: Tensor) -> Tensor:
        return self.tree().evaluate(x)


class Activation(nn.Module):
    def __init__(self, expression: Expression):
        super().__init__()
        self.expression = expression

    def forward(self, x):
        return self.expression.apply(x)


def random_expression(rng: random.Random) -> Expression:
    return Expression(rng.choice(UNARY), rng.choice(UNARY), rng.choice(BINARY))


def mutate(expr: Expression, rng: random.Random) -> Expression:
    fields = [expr.left, expr.right, expr.op]
    index = rng.randrange(3)
    choices = (UNARY, UNARY, BINARY)[index]
    fields[index] = rng.choice([v for v in choices if v != fields[index]])
    return Expression(*fields)
