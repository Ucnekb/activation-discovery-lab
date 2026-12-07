# Experimental protocol

Status: proposed; no hypothesis has been verified or falsified by the smoke test.

## Common controls

Pre-register datasets, architecture-family splits, grammar, fixed hyperparameter budgets, baselines, seed count, effect sizes, confidence intervals and stopping rules. Separate meta-training, meta-validation and held-out meta-test families; isolate data splits within each task. Use validation only for candidate selection and evaluate the chosen candidate once on a separate test set. Avoid sharing backbone weights across families. Use paired data and initialization seeds, independent search seeds, and report failures. Repeat on multiple architectures per family and multiple datasets so architecture and dataset are not confounded.

Include fixed ReLU, SiLU, GELU and tanh; random and evolutionary searches over the same grammar; and where practical a properly tuned surrogate such as AQuaSurF. Report candidate evaluations, model training steps, peak memory, accelerator time, wall time, policy meta-training cost, and amortized total cost at multiple numbers of target tasks. Treat public benchmark test metrics as held out throughout search. Do not treat repeated measurements on one architecture as independent families.

## Hypotheses and proposed decisions

- **H1: architecture-function association.** Measure out-of-family predictive performance for function ranks using architecture and expression descriptors against an expression-only predictor. Use family-level held-out splits and permutation tests. A negligible improvement with a narrow confidence interval would argue against useful association under the tested distribution.
- **H2: policy transfer.** Train on several architecture families, freeze the generator, and evaluate on unseen families. Compare held-out selection regret and final test accuracy against unconditioned and randomized-conditioning policies with matched target budgets. A lack of improvement across families is evidence against transfer in the tested setting, not a universal disproof.
- **H3: sample efficiency.** Plot best validation accuracy versus target and total compute for policy, random, evolution, and surrogate methods; include meta-training cost, paired independent runs and uncertainty. Compare time or evaluations to a pre-specified accuracy threshold and include failures to reach it.
- **H4: deployment.** Export a fixed expression and compare output and gradients before/after simplification on representative and adversarial inputs across intended dtypes and devices, with explicit tolerances; benchmark end-to-end inference without the generator. A mismatch or unsupported operation falsifies the corresponding deployment claim.
- **H5: multi-objective trade-offs.** Compare held-out Pareto fronts for test accuracy, time-to-target, gradient stability and measured device latency, with fixed budgets and uncertainty. Use a predeclared hypervolume reference point and independently remeasure selected candidates. Failure to improve the front challenges the hypothesis.

## Known gaps

The smoke pipeline does not implement this protocol. It uses one family instance per family, tiny synthetic data, a single validation split and a limited fixed-depth grammar. The naive evolutionary baseline has no population, crossover or tunable selection; recorded CPU wall times are illustrative. It does not save policy checkpoints or evaluate independently selected candidates on a test set. Metrics for learning speed, gradient stability and latency, symbolic simplification, real datasets, architecture graph descriptors and hypervolume are unimplemented.
