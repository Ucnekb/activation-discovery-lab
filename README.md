# Activation Discovery Lab

A research prototype for learning a policy that proposes symbolic activation functions conditioned on neural-network architecture descriptors. Cross-architecture policy transfer is an **open hypothesis**, not an established result of this project.

The current implementation has a small closed grammar, a PyTorch generator trained with REINFORCE, a random search baseline, a simple mutation-based evolutionary baseline, and a synthetic image-classification smoke experiment with a held-out architecture family. The resulting expression can run without the generator as a normal PyTorch module. See the [literature review](docs/research/literature_review.md) and [experimental protocol](docs/research/protocol.md).

## Quick start

Python 3.10 or newer and PyTorch are required.

```sh
python -m pip install -e ".[test]"
python -m pytest
python -m actdiscover.cli --seed 0 --meta-trials 6 --budget 4 --steps 8 --holdout residual --output results/smoke.json --database results/experiments.sqlite
```

The smoke run is deliberately tiny and uses artificial data. It does not test statistical significance, real-world performance, transfer superiority, inference latency, or the research hypotheses. It uses validation accuracy for candidate search and provides no independent test-set estimate. Wall time varies across machines. Treat the simple evolution implementation as a baseline prototype, not a reproduction of PANGAEA or AQuaSurF.

## Grammar and deployment

The generator combines two unary transformations of `x` using an addition, multiplication, or maximum. Expressions are saved as JSON operator names and interpreted through a fixed allowlist; no arbitrary code is evaluated. `Activation(Expression(...))` computes the formula directly using PyTorch operations and does not call the generator at inference. There is no general symbolic simplifier or standalone code exporter yet, and removing the generator does not guarantee low activation latency.

## Scope and research status

The included models are small MLP, CNN, and residual networks, and the included dataset is synthetic. Transformer, YOLO, real datasets, Act-Bench import, robust experiment tracking, statistical analysis, Pareto optimization, latency profiling, and export validation are future work. The implementation does not establish the novelty of a sampled formula and does not yet implement unrestricted expression trees.

The full tree API lives in `actdiscover.expressions`; the smoke search uses a smaller fixed-depth subset. The numeric diagnostics are available in `actdiscover.validators` but are not yet connected to search. Read [research status](RESEARCH_STATUS.md) before interpreting results. For Colab, upload this folder to Drive, open `notebooks/activation_discovery_smoke.ipynb`, set `PROJECT_DIR`, and run the cells; the notebook has not yet been executed in Colab.

The project is available under the [MIT License](LICENSE). External datasets and dependencies may have separate licenses; see the [license decision](docs/license_decision.md). The long-term `ActivationDiscovery.from_pretrained` API and pretrained models are not implemented.
