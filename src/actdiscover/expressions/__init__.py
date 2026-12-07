"""Whitelist-based expression trees; protected operators have explicit semantics."""
from dataclasses import dataclass
import json
import math
import random
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

# Arity is also the grammar used by generators and deserialization.
ARITY = {"x": 0, "const": 0, "add": 2, "sub": 2, "mul": 2, "div": 2,
         "abs": 1, "square": 1, "sqrt": 1, "tanh": 1, "sigmoid": 1,
         "softplus": 1, "relu": 1, "sin": 1, "cos": 1, "exp": 1,
         "log": 1, "min": 2, "max": 2}
COMMUTATIVE = {"add", "mul", "min", "max"}


@dataclass(frozen=True)
class Node:
    op: str
    children: tuple = ()
    value: float | None = None

    def __post_init__(self):
        if self.op not in ARITY or len(self.children) != ARITY[self.op]:
            raise ValueError("Unknown operator or incorrect arity")
        if not all(isinstance(child, Node) for child in self.children):
            raise ValueError("Children must be expression nodes")
        if self.op == "const":
            if isinstance(self.value, bool) or not isinstance(self.value, (float, int)) or not math.isfinite(self.value):
                raise ValueError("Constant must be finite")
        elif self.value is not None:
            raise ValueError("Only constants have values")

    def to_dict(self):
        result = {"op": self.op}
        if self.op == "const":
            result["value"] = float(self.value)
        if self.children:
            result["children"] = [child.to_dict() for child in self.children]
        return result

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, data, depth=0):
        if depth > 32 or not isinstance(data, dict) or "op" not in data:
            raise ValueError("Invalid expression tree")
        op = data["op"]
        if not isinstance(op, str) or op not in ARITY:
            raise ValueError("Unknown operator")
        keys = {"op"} | ({"value"} if op == "const" else set()) | ({"children"} if ARITY[op] else set())
        if set(data) != keys:
            raise ValueError("Invalid node fields")
        children = data.get("children", [])
        if not isinstance(children, list) or len(children) != ARITY[op]:
            raise ValueError("Invalid children")
        return cls(op, tuple(cls.from_dict(child, depth + 1) for child in children), data.get("value"))

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    def tokens(self):
        return [str(self.value) if self.op == "const" else self.op] + [token for child in self.children for token in child.tokens()]

    def canonical(self):
        children = tuple(child.canonical() for child in self.children)
        if self.op in COMMUTATIVE:
            children = tuple(sorted(children, key=lambda child: child.to_json()))
        return Node(self.op, children, self.value)

    def digest(self):
        return hashlib.sha256(self.canonical().to_json().encode()).hexdigest()

    def complexity(self):
        return 1 + sum(child.complexity() for child in self.children)

    def evaluate(self, x):
        if self.op == "x":
            return x
        if self.op == "const":
            return torch.full_like(x, self.value)
        a = self.children[0].evaluate(x)
        b = self.children[1].evaluate(x) if len(self.children) == 2 else None
        # Domains: div uses sign-preserving |denominator| >= 1e-4; sqrt(abs(x)+eps),
        # log(abs(x)+eps), exp(clamp(x,-10,10)). Clamps are part of the expression semantics.
        if self.op == "div":
            eps = 1e-4
            denom = torch.where(b < 0, -torch.clamp(b.abs(), min=eps), torch.clamp(b.abs(), min=eps))
            return a / denom
        operations = {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b,
                      "abs": lambda: a.abs(), "square": lambda: a.square(),
                      "sqrt": lambda: torch.sqrt(a.abs() + 1e-4), "tanh": lambda: a.tanh(),
                      "sigmoid": lambda: a.sigmoid(), "softplus": lambda: F.softplus(a),
                      "relu": lambda: F.relu(a), "sin": lambda: a.sin(), "cos": lambda: a.cos(),
                      "exp": lambda: torch.exp(a.clamp(-10, 10)),
                      "log": lambda: torch.log(a.abs() + 1e-4),
                      "min": lambda: torch.minimum(a, b), "max": lambda: torch.maximum(a, b)}
        return operations[self.op]()


class CompiledExpression(nn.Module):
    """Direct PyTorch execution with no runtime code evaluation."""
    def __init__(self, root):
        super().__init__()
        self.root = root

    def forward(self, x):
        return self.root.evaluate(x)


def random_tree(rng: random.Random, depth=2):
    if depth <= 0 or rng.random() < 0.25:
        return Node("x") if rng.random() < 0.8 else Node("const", value=rng.choice([-1., 0.5, 1.]))
    op = rng.choice([name for name, arity in ARITY.items() if arity])
    return Node(op, tuple(random_tree(rng, depth - 1) for _ in range(ARITY[op])))
