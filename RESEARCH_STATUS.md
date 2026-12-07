# Research status

## Initial session — 2026-12-07

Research status: **no hypothesis has been verified or falsified**. The implemented prototype is not ready for publication as an empirical study.

### Implemented and checked

- Operator-whitelisted expression trees, JSON parsing/serialization, tree evaluation in PyTorch, bounded random tree generation, prefix tokens, complexity and commutative canonical fingerprints.
- A separate fixed-depth compositional grammar, simple mutation search and a small descriptor-conditioned policy updated from validation rewards. Model traversal supplies descriptors; it is not a graph encoder. There is no autoregressive generator or persistent policy checkpoint.
- Sampled numerical diagnostics, fourteen baseline factories, a minimal SQLite record store, synthetic MLP/CNN/residual networks and a CLI smoke experiment. Diagnostics and record fields are incomplete and diagnostics are not yet integrated into candidate screening.
- Local checks on Python 3.13.5 and PyTorch 2.7.1 CPU: `python -m pytest -q`: **9 passed, 0 failed**; `python -m ruff check src tests --select E9,F63,F7,F82`: passed; `python -m pip install -e . --no-deps`: passed. The restricted Ruff selection is an error check, not a complete style audit. An initial pytest invocation failed because a UTF-8 BOM in `pyproject.toml` was rejected; the BOM was removed and the later checks passed. An initial Ruff invocation failed because Ruff was not installed; it was installed and the later check passed.
- The notebook's JSON structure was checked locally; it has not been executed in Google Colab. GitHub Actions configuration has not run remotely. GPU, mixed precision, packaging on other Python versions, deployment formats and checkpoint recovery were not tested.

### Actual smoke run

Command: `python -m actdiscover.cli --seed 0 --meta-trials 6 --budget 4 --steps 8 --holdout residual --output results/smoke.json --database results/experiments.sqlite`.

On a synthetic 8x8 image classification problem, six source-family evaluations used small MLP/CNN models; the residual family was held out of policy training. Each search method evaluated four candidates on the residual model, with eight training steps per candidate and 64 validation examples. The best validation accuracies in this one run were random **0.703125**, simple evolution **0.5625**, and policy **0.578125**. These are search-selected validation metrics from one seed, not independent test performance, significance evidence or a comparison with matched total compute. The policy also incurs the six meta-training evaluations. Selection on target validation means the run is not a zero-shot test.

The ignored local `results/smoke.json` contains candidate records and timing; `results/experiments.sqlite` stores whole-run records. Non-finite candidate evaluations currently return zero without an explicit per-candidate failure reason; run-level exceptions are saved when `--database` is used. This must be fixed before research use. These files are not intended for version control.

### Outstanding work and risks

The fixed-depth policy is not integrated with the full tree grammar, and neither simplification nor symbolic differentiation, arbitrary tree mutation/crossover, full equivalence detection, Act-Bench loading, critic, full experience provenance, Pareto search, real datasets, independent test selection, true zero/few-shot evaluation, pretrained weights, checkpoint/resume, model replacement, export formats or high-quality leakage safeguards are implemented. Structural descriptors omit many architecture characteristics. One family instance per group cannot establish generalization; candidate and dataset overlap may leak information. The generator weight-update test demonstrates an optimization step, not improvement or learned transferable knowledge. The expression validator observes finite samples and does not prove global behavior.

Act-Bench licensing limits commercial use; see the literature review before acquisition. The project uses the MIT License; external datasets and dependencies remain subject to their own terms.
