import json
import random

import pytest
import torch

from actdiscover.cli import run
from actdiscover.grammar import Activation, Expression, mutate
from actdiscover.policy import Generator


def test_expression_values_gradients_and_roundtrip():
    expr = Expression("identity", "sigmoid", "mul")
    x = torch.tensor([-2., 0., 2.], requires_grad=True)
    actual = Activation(Expression.from_json(expr.to_json()))(x)
    expected = x * torch.sigmoid(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


def test_invalid_operators_rejected():
    with pytest.raises(ValueError):
        Expression.from_json(json.dumps({"left": "__import__", "right": "identity", "op": "mul"}))


def test_policy_learns_and_mutation_changes_expression():
    torch.manual_seed(8)
    policy = Generator()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    before = [p.detach().clone() for p in policy.parameters()]
    expr, logp = policy.sample([1., 0., 0.5])
    (-logp).backward()
    optimizer.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    assert mutate(expr, random.Random(2)) != expr


def test_smoke_holdout_and_budget():
    result = run(seed=1, meta_trials=2, budget=2, steps=1, holdout="residual")
    assert "residual" not in result["training_families"]
    assert all(row["family"] != "residual" for row in result["meta_training_trials"])
    assert set(result["searches"]) == {"random", "evolution", "policy"}
    assert all(len(search["trials"]) == 2 for search in result["searches"].values())
