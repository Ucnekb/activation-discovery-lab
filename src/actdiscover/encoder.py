"""Low-cost structural descriptors, independent of model names."""
import math
from torch import nn


def encode(model):
    layers = [layer for layer in model.modules() if layer is not model and not list(layer.children())]
    total = max(len(layers), 1)
    conv = sum(isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) for layer in layers)
    attention = sum(isinstance(layer, nn.MultiheadAttention) for layer in model.modules())
    params = sum(p.numel() for p in model.parameters())
    return {"leaf_layers": len(layers), "parameter_count": params,
            "log_parameter_count": math.log1p(params), "convolution_ratio": conv / total,
            "attention_count": attention,
            "layer_types": [type(layer).__name__ for layer in layers]}
