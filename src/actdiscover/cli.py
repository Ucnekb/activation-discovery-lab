"""Command-line smoke experiment; outputs JSON, not a scientific benchmark."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from .experiment import FAMILIES, architecture_features, evaluate
from .grammar import mutate, random_expression
from .policy import Generator


def score(family, expression, seed, steps):
    # Model initialization is paired without disturbing the policy's sampling RNG.
    with torch.random.fork_rng():
        return evaluate(family, expression, seed, steps)


def run(seed=0, meta_trials=4, budget=4, steps=8, holdout="residual"):
    if min(meta_trials, budget, steps) < 1:
        raise ValueError("Trial counts and training steps must be positive")
    if holdout not in FAMILIES:
        raise ValueError("Unknown holdout family")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    policy = Generator()
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    training_families = [name for name in FAMILIES if name != holdout]
    history = []
    started = time.perf_counter()
    baseline = 0.5
    for index in range(meta_trials):
        family = training_families[index % len(training_families)]
        expression, log_prob = policy.sample(architecture_features(family))
        reward = score(family, expression, seed + index, steps)
        opt.zero_grad()
        (-(reward - baseline) * log_prob).backward()
        opt.step()
        baseline = 0.9 * baseline + 0.1 * reward
        history.append({"family": family, "expression": json.loads(expression.to_json()), "validation_accuracy": reward})
    meta_seconds = time.perf_counter() - started
    searches = {}
    for method in ("random", "evolution", "policy"):
        records = []
        best = None
        started = time.perf_counter()
        for index in range(budget):
            if method == "policy":
                with torch.no_grad():
                    expr, _ = policy.sample(architecture_features(holdout))
            elif method == "evolution" and best is not None:
                expr = mutate(best[1], rng)
            else:
                expr = random_expression(rng)
            # Identical evaluation seed for candidates in a trial; smoke test only.
            reward = score(holdout, expr, seed + 10000, steps)
            records.append({"expression": json.loads(expr.to_json()), "validation_accuracy": reward})
            if best is None or reward > best[0]:
                best = (reward, expr)
        searches[method] = {"trials": records, "best_validation_accuracy": best[0],
                            "search_seconds": time.perf_counter() - started}
    return {"warning": "Synthetic smoke test, not evidence for research hypotheses.",
            "seed": seed, "steps_per_candidate": steps, "training_families": training_families,
            "holdout_family": holdout, "meta_training_trials": history,
            "meta_training_seconds": meta_seconds, "searches": searches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--meta-trials", type=int, default=4)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--holdout", choices=FAMILIES, default="residual")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--database", type=Path, help="Append the full smoke-run record to SQLite")
    args = parser.parse_args()
    try:
        result = run(args.seed, args.meta_trials, args.budget, args.steps, args.holdout)
    except Exception as exc:
        if args.database:
            from .memory import ExperimentStore
            args.database.parent.mkdir(parents=True, exist_ok=True)
            ExperimentStore(args.database).append({"status": "failed", "error": str(exc), "seed": args.seed})
        raise
    if args.database:
        from .memory import ExperimentStore
        args.database.parent.mkdir(parents=True, exist_ok=True)
        ExperimentStore(args.database).append({"status": "completed", "result": result})
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
