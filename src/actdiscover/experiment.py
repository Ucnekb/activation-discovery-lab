"""Small synthetic image classification problems for pipeline smoke tests."""
import torch
from torch import nn
from .grammar import Activation

FAMILIES = ("mlp", "cnn", "residual")


class Residual(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.activation = activation

    def forward(self, x):
        return self.activation(x + self.conv(x))


def model_for(family, expression):
    activation = Activation(expression)
    if family == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(64, 16), activation, nn.Linear(16, 2))
    if family == "cnn":
        return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), activation,
                             nn.Flatten(), nn.Linear(256, 2))
    if family == "residual":
        return nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), activation,
                             Residual(Activation(expression)), nn.Flatten(), nn.Linear(256, 2))
    raise ValueError(f"Unknown architecture family: {family}")


def data(seed, n):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 8, 8, generator=g)
    y = (x[:, :, :4, :].mean(dim=(1, 2, 3)) > x[:, :, 4:, :].mean(dim=(1, 2, 3))).long()
    return x, y


def evaluate(family, expression, seed, steps=8):
    """Return validation accuracy; the same seed pairs initialization and data across methods."""
    torch.manual_seed(seed)
    net = model_for(family, expression)
    train_x, train_y = data(seed + 1000, 64)
    val_x, val_y = data(seed + 2000, 64)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
    net.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(net(train_x), train_y)
        if not torch.isfinite(loss):
            return 0.0
        loss.backward()
        optimizer.step()
    net.eval()
    with torch.no_grad():
        logits = net(val_x)
        if not torch.isfinite(logits).all():
            return 0.0
        return (logits.argmax(dim=1) == val_y).float().mean().item()


def architecture_features(family):
    """Structural, activation-independent descriptors obtained by model traversal."""
    from .encoder import encode
    from .grammar import Expression
    with torch.random.fork_rng():
        model = model_for(family, Expression("identity", "identity", "add"))
    descriptor = encode(model)
    return [descriptor["convolution_ratio"], descriptor["leaf_layers"] / 10.0,
            descriptor["log_parameter_count"] / 16.0]
