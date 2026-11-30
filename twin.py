"""
twin.py - a DIGITAL TWIN (a computer copy) of a kidney exchange programme, run for 12 months.

Every month:
  1. new patient-donor pairs arrive (about 8 per month),
  2. some waiting pairs drop out (about 3% per month: too ill, found another donor, etc.),
  3. if it is a matching month, the matcher picks swap loops from the current waiting pool,
  4. the TRUE hidden rule decides if each chosen loop really works.
     A loop works only if ALL its transplants work (same rule as the optimizer).
     Simplification: if a loop fails, its pairs go back to the waiting pool and can try again.

We compare 4 matching policies on exactly the same arrivals.
Simulated data. Educational demo. Not a medical tool.
"""

import os

import numpy as np
import pandas as pd

from data import make_match_history, make_pairs
from model import build_graph, cycle_arrows, find_cycles, solve_optimal, train_success_model

# The 4 policies we compare.
#   every    = run the matcher every N months
#   mode     = "count" (most transplants) or "expected" (most expected successes)
#   fairness = bonus for each high-PRA patient helped
POLICIES = {
    "(a) Monthly + count": {"every": 1, "mode": "count", "fairness": 0.0},
    "(b) Monthly + expected": {"every": 1, "mode": "expected", "fairness": 0.0},
    "(c) Monthly + expected + fairness 1": {"every": 1, "mode": "expected", "fairness": 1.0},
    "(d) Every 3 months + expected": {"every": 3, "mode": "expected", "fairness": 0.0},
}

N_MONTHS = 12
START_POOL = 30          # pairs already waiting when the programme starts (month 0)
ARRIVALS_PER_MONTH = 8   # average new pairs per month
DROPOUT_PER_MONTH = 0.03 # each waiting pair has a 3% chance to leave each month


# Makes ALL pairs that will ever join in this run, and the month each one arrives.
# Month 0 = the starting pool. The number of arrivals each month is random (Poisson, average 8).
def make_arrivals(seed):
    rng = np.random.default_rng(seed)
    counts = [START_POOL] + list(rng.poisson(ARRIVALS_PER_MONTH, size=N_MONTHS))
    pairs = make_pairs(sum(counts), seed=seed)
    pairs["arrival_month"] = np.repeat(np.arange(N_MONTHS + 1), counts)
    return pairs


# Runs one policy for 12 months on a fixed list of arrivals. Returns the results after 12 months.
def run_policy(arrivals, model, policy, seed):
    rng = np.random.default_rng(seed)     # same random stream for every policy = fair comparison
    waiting = arrivals[arrivals["arrival_month"] == 0]
    successful = 0
    wait_times = []
    high_pra_helped = 0
    dropped_out = 0

    for month in range(1, N_MONTHS + 1):
        # 1. New pairs arrive.
        waiting = pd.concat([waiting, arrivals[arrivals["arrival_month"] == month]])

        # 2. Some waiting pairs drop out.
        leaves = rng.random(len(waiting)) < DROPOUT_PER_MONTH
        dropped_out += int(leaves.sum())
        waiting = waiting[~leaves]

        # 3. Matching month? Then build the graph and choose loops.
        if month % policy["every"] != 0 or len(waiting) < 2:
            continue
        graph = build_graph(waiting, model, seed=seed)
        cycles = find_cycles(graph, max_len=3)
        chosen = solve_optimal(waiting, cycles, graph, policy["mode"], policy["fairness"])

        # 4. The TRUE rule decides if each loop works.
        done = []
        for cycle in chosen:
            coin_flips = [rng.random() < graph[g][t]["true_prob"] for g, t in cycle_arrows(cycle)]
            if all(coin_flips):
                successful += len(cycle)
                for pair_id in cycle:
                    wait_times.append(month - graph.nodes[pair_id]["arrival_month"])
                    if graph.nodes[pair_id]["patient_pra"] == "high":
                        high_pra_helped += 1
                done.extend(cycle)
        waiting = waiting[~waiting["pair_id"].isin(done)]

    return {
        "real_successful": successful,
        "avg_wait_months": round(float(np.mean(wait_times)), 2) if wait_times else 0.0,
        "high_pra_helped": high_pra_helped,
        "still_waiting": len(waiting),
        "dropped_out": dropped_out,
    }


# Runs every policy on n_seeds different random worlds. Returns one row per (seed, policy).
def run_twin(n_seeds=10):
    rows = []
    for seed in range(n_seeds):
        arrivals = make_arrivals(seed)
        model, _, _ = train_success_model(make_match_history(2000, seed=1000 + seed), seed=seed)
        for name, policy in POLICIES.items():
            result = run_policy(arrivals, model, policy, seed)
            rows.append({"seed": seed, "policy": name, "total_pairs": len(arrivals), **result})
    return pd.DataFrame(rows)


# Averages the results over all seeds, one row per policy (with min and max for real successes).
def summarize_twin(twin_df):
    summary = twin_df.groupby("policy").agg(
        real_successful=("real_successful", "mean"),
        real_successful_min=("real_successful", "min"),
        real_successful_max=("real_successful", "max"),
        avg_wait_months=("avg_wait_months", "mean"),
        high_pra_helped=("high_pra_helped", "mean"),
        still_waiting=("still_waiting", "mean"),
        dropped_out=("dropped_out", "mean"),
    )
    return summary.round(2).reset_index()


# When run as "python twin.py": run the twin over 10 seeds and save the results.
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    twin = run_twin(n_seeds=10)
    twin.to_csv("results/twin.csv", index=False)
    print(summarize_twin(twin).to_string(index=False))
