import random

import pytest
import torch

from actdiscover.baselines import BASELINES
from actdiscover.encoder import encode
from actdiscover.experiment import model_for
from actdiscover.expressions import CompiledExpression, Node, random_tree
from actdiscover.grammar import Expression
from actdiscover.memory import ExperimentStore
from actdiscover.validators import validate


def test_expression_tree_roundtrip_and_commutativity():
    x, c = Node("x"), Node("const", value=0.5)
    a = Node("add", (x, c))
    b = Node("add", (c, x))
    assert Node.from_json(a.to_json()) == a
    assert a.digest() == b.digest()
    assert a.complexity() == 3
    assert a.tokens() == ["add", "x", "0.5"]


def test_unsafe_tree_rejected():
    with pytest.raises(ValueError):
        Node.from_json('{"op":"eval"}')
    with pytest.raises(ValueError):
        Node.from_json('{"op":"add","children":[]}')


def test_autograd_and_protected_operators():
    x = Node("x")
    root = Node("div", (Node("sin", (x,)), Node("add", (Node("square", (x,)), Node("const", value=1)))))
    assert torch.autograd.gradcheck(CompiledExpression(root), (torch.tensor([0.3, -0.7], dtype=torch.double, requires_grad=True),))
    assert torch.isfinite(CompiledExpression(Node("log", (x,)))(torch.tensor([0., -1., 1.]))).all()


def test_random_tree_and_numerical_validator():
    tree = random_tree(random.Random(3))
    result = validate(CompiledExpression(tree), samples=16)
    assert set(result["distributions"]) == {"normal", "uniform", "heavy_tailed", "sparse", "extreme", "near_zero"}
    assert "not universal proofs" in result["interpretation"]


def test_baselines_encoder_and_memory(tmp_path):
    for factory in BASELINES.values():
        assert factory()(torch.randn(2, 3)).shape == (2, 3)
    features = encode(model_for("cnn", Expression("identity", "sigmoid", "mul")))
    assert features["parameter_count"] > 0 and features["convolution_ratio"] > 0
    store = ExperimentStore(tmp_path / "experiments.sqlite")
    store.append({"status": "failed", "error": "example"})
    store.append({"status": "completed", "seed": 2})
    assert [record["status"] for record in store.records()] == ["failed", "completed"]
