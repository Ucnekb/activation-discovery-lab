# Roadmap and acceptance criteria

Status reflects the initial prototype, not a claim of completion. Criteria apply to all listed components.

| Phase | Status | Acceptance criteria |
|---|---|---|
| 0 Research foundation | Partial | Primary sources reviewed with study-specific datasets and limitations; preregistered experiments, architecture design and reproducibility documented. |
| 1 Mathematical foundation | Partial | Full tree operators, safe parser, crossover, mutation, tested simplification, symbolic derivatives, mixed-precision validation and baselines pass unit and integration tests. |
| 2 Experience infrastructure | Partial | Verified Act-Bench loader, provenance, checksums, split controls and complete SQLite/Parquet records; failures preserved. |
| 3 Performance prediction | Not started | Linear, tree, boosting and neural critics compared on held-out architecture families with ranking, calibration and uncertainty metrics. |
| 4 Activation discovery | Partial | Comparable grammar-constrained random, evolutionary and autoregressive neural generators with reproducible budgets and learning tests. |
| 5 Meta-learning | Partial | Independent inner/outer loops, critic learning, multi-objective search, resumable checkpoints, failure handling and CPU/GPU integration tests. |
| 6 Architecture transfer | Not started | Frozen, zero-shot and few-shot methods evaluated using family-grouped, leakage-resistant splits and independent test sets. |
| 7 Real-world evaluation | Not started | Reproducible multi-seed image, language and/or detection benchmarks with hardware profiling and complete cost accounting. |
| 8 Release | Not started | License chosen, package and documentation reviewed, CI passes, datasets and checkpoints distributed legally, experimental report independently reproducible. |

Immediate next work: connect a flexible tree generator to the policy, validate candidate trees before training, implement architecture-family and expression-group split protections, and add independent test evaluation and real datasets. Expand recording before interpreting any study.
