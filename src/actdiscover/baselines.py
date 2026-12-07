"""Standard PyTorch baseline factories."""
from torch import nn

BASELINES = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "prelu": nn.PReLU,
             "elu": nn.ELU, "selu": nn.SELU, "gelu": nn.GELU, "silu": nn.SiLU,
             "mish": nn.Mish, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid,
             "softplus": nn.Softplus, "hardswish": nn.Hardswish,
             "softsign": nn.Softsign, "identity": nn.Identity}
