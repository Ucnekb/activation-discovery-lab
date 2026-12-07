"""A descriptor-conditioned categorical generator trained by REINFORCE."""
import torch
from torch import nn
from torch.distributions import Categorical
from .grammar import Expression, UNARY, BINARY


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 15))

    def distributions(self, features):
        logits = self.network(torch.as_tensor(features, dtype=torch.float32))
        return [Categorical(logits=part) for part in logits.split([6, 6, 3])]

    def sample(self, features):
        ds = self.distributions(features)
        actions = [d.sample() for d in ds]
        expression = Expression(UNARY[actions[0].item()], UNARY[actions[1].item()], BINARY[actions[2].item()])
        return expression, sum(d.log_prob(a) for d, a in zip(ds, actions))
