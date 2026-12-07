"""Finite-sample numerical diagnostics, not mathematical proofs."""
import torch


def validate(module, seed=0, dtype=torch.float32, samples=128):
    if samples < 2:
        raise ValueError("At least two samples are required")
    g = torch.Generator().manual_seed(seed)
    distributions = {
        "normal": torch.randn(samples, generator=g),
        "uniform": 20 * torch.rand(samples, generator=g) - 10,
        "heavy_tailed": torch.randn(samples, generator=g) / torch.randn(samples, generator=g).abs().clamp_min(0.01),
        "sparse": torch.randn(samples, generator=g) * (torch.rand(samples, generator=g) < 0.1),
        "extreme": torch.linspace(-100, 100, samples),
        "near_zero": torch.linspace(-1e-6, 1e-6, samples),
    }
    results = {}
    for name, values in distributions.items():
        x = values.to(dtype).requires_grad_(True)
        try:
            y = module(x)
            grad = torch.autograd.grad(y.sum(), x)[0] if y.requires_grad else torch.zeros_like(x)
            finite = torch.isfinite(y) & torch.isfinite(grad)
            abs_grad = grad[finite].abs().float()
            results[name] = {"finite_fraction": finite.float().mean().item(),
                             "max_abs_gradient": abs_grad.max().item() if abs_grad.numel() else None,
                             "saturation_fraction": (abs_grad < 1e-6).float().mean().item() if abs_grad.numel() else None,
                             "error": None}
        except (RuntimeError, ValueError) as exc:
            results[name] = {"finite_fraction": 0.0, "error": str(exc)}
    return {"dtype": str(dtype), "samples_per_distribution": samples,
            "interpretation": "sampled observations, not universal proofs", "distributions": results}
