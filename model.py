"""
model.py - the brain of KidneySwap.

Steps (each is one small function):
  1. blood rules           -> blood_compatible (lives in data.py, imported here)
  2. ML success model      -> train_success_model (logistic regression vs random forest)
  3. compatibility graph   -> build_graph
  4. find swap loops       -> find_cycles
  5. best set of loops     -> solve_optimal (PuLP + free CBC solver)
  6. simple baseline       -> solve_greedy
  7. results               -> summarize
  8. proof                 -> replay_test / run_replay_experiment

Simulated data. Educational demo. Not a medical tool.
"""

import os

import networkx as nx
import numpy as np
import pandas as pd
import pulp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Step 1: blood rules, crossmatch chances, HLA and the hidden rule. Written once in data.py.
from data import (CROSSMATCH_POSITIVE_CHANCE, PRA_TO_NUMBER, blood_compatible, hla_mismatch,
                  make_match_history, make_pairs, true_success_chance)

# The 5 inputs the ML model looks at for one donor -> patient match.
FEATURES = ["same_blood_group", "age_gap", "donor_age", "patient_pra_level", "hla_mismatch"]


# Splits the history: 75% to learn from, 25% kept hidden for testing.
# "stratify" keeps the same success rate in both parts.
def split_history(history_df, seed=0):
    return train_test_split(history_df[FEATURES], history_df["success"],
                            test_size=0.25, random_state=seed, stratify=history_df["success"])


# Measures a trained model on the hidden test part.
# accuracy = share of correct yes/no guesses.
# ROC AUC = how well the model ranks good matches above bad ones (0.5 = guessing, 1.0 = perfect).
def evaluate_model(model, X_test, y_test):
    accuracy = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return accuracy, auc


# Step 2: trains TWO models on the same data and tests both on the same hidden test set:
#   - logistic regression: draws one smooth "line" through the inputs
#   - random forest: many small decision trees that vote
# Keeps the one with the higher ROC AUC, because the optimizer needs good CHANCES,
# not just good yes/no answers. AUC checks the chances; accuracy only checks yes/no.
# Returns: best model, its name, and a small results table.
def train_success_model(history_df, seed=0):
    X_train, X_test, y_train, y_test = split_history(history_df, seed)

    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=seed),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        accuracy, auc = evaluate_model(model, X_test, y_test)
        rows.append({"model": name, "accuracy": round(accuracy, 3), "roc_auc": round(auc, 3)})

    results = pd.DataFrame(rows)
    best_name = results.loc[results["roc_auc"].idxmax(), "model"]
    return models[best_name], best_name, results


# Makes the 5 ML inputs for "donor of pair `giver` gives to patient of pair `taker`".
def match_features(giver, taker):
    return {
        "same_blood_group": int(giver["donor_blood"] == taker["patient_blood"]),
        "age_gap": abs(giver["donor_age"] - taker["patient_age"]),
        "donor_age": giver["donor_age"],
        "patient_pra_level": PRA_TO_NUMBER[taker["patient_pra"]],
        "hla_mismatch": hla_mismatch(giver["donor_hla"], taker["patient_hla"]),
    }


# Simulated crossmatch test between the donor of pair `giver_id` and the patient of pair `taker_id`.
# Each donor-patient combination gets its OWN fixed random number (from seed, giver_id, taker_id),
# so the test gives the same answer every time, even when other pairs join or leave.
def crossmatch_positive(giver_id, taker_id, patient_pra, seed=0):
    rng = np.random.default_rng([seed, giver_id, taker_id])
    return rng.random() < CROSSMATCH_POSITIVE_CHANCE[patient_pra]


# Step 3: builds the compatibility graph.
# Dot (node) = one patient-donor pair.
# Arrow (edge) from i to j = donor of pair i can give to patient of pair j
# (blood fits AND the simulated crossmatch test is negative).
# Each arrow stores:
#   "prob"      = the ML model's PREDICTED chance of success (used to choose swaps)
#   "true_prob" = the hidden rule's TRUE chance (used ONLY to test choices later, never to choose)
def build_graph(pairs_df, success_model, seed=0):
    graph = nx.DiGraph()
    rows = pairs_df.to_dict("records")

    for row in rows:
        graph.add_node(row["pair_id"], **row)

    # First collect every possible arrow and its ML inputs.
    arrows = []
    feature_rows = []
    for giver in rows:
        for taker in rows:
            if giver["pair_id"] == taker["pair_id"]:
                continue  # a pair cannot give to itself (they are incompatible)
            if not blood_compatible(giver["donor_blood"], taker["patient_blood"]):
                continue  # blood does not fit
            if crossmatch_positive(giver["pair_id"], taker["pair_id"], taker["patient_pra"], seed):
                continue  # tissue does not fit
            arrows.append((giver["pair_id"], taker["pair_id"]))
            feature_rows.append(match_features(giver, taker))

    # Then ask the ML model for all success chances in one go (faster than one by one).
    if arrows:
        X = pd.DataFrame(feature_rows, columns=FEATURES)
        predicted = success_model.predict_proba(X)[:, 1]  # column 1 = chance of success
        true = true_success_chance(X["same_blood_group"], X["age_gap"], X["donor_age"],
                                   X["patient_pra_level"], X["hla_mismatch"])
        for (i, j), p, t in zip(arrows, predicted, true):
            graph.add_edge(i, j, prob=float(p), true_prob=float(t))

    return graph


# Step 4: finds all swap loops (cycles) of length 2 and 3. Our own simple method.
# 2-loop: a -> b -> a.   3-loop: a -> b -> c -> a.
# To avoid counting the same loop twice (a,b,c) / (b,c,a) / (c,a,b),
# we only keep a loop when it STARTS at its smallest pair_id.
def find_cycles(graph, max_len=3):
    cycles = []
    for a in graph.nodes:
        for b in graph.successors(a):
            if b <= a:
                continue
            # 2-loop: a gives to b, and b gives back to a
            if graph.has_edge(b, a):
                cycles.append((a, b))
            # 3-loop: a gives to b, b gives to c, c gives back to a
            if max_len >= 3:
                for c in graph.successors(b):
                    if c <= a or c == b:
                        continue
                    if graph.has_edge(c, a):
                        cycles.append((a, b, c))
    return cycles


# Lists the arrows of a loop: (a,b,c) -> [(a,b), (b,c), (c,a)]. The last pair gives back to the first.
def cycle_arrows(cycle):
    return [(cycle[k], cycle[(k + 1) % len(cycle)]) for k in range(len(cycle))]


# Chance that EVERY transplant in a loop succeeds = multiply the arrow chances.
# key="prob" uses the ML prediction. key="true_prob" uses the hidden truth (testing only).
def cycle_success_chance(cycle, graph, key="prob"):
    chance = 1.0
    for giver, taker in cycle_arrows(cycle):
        chance *= graph[giver][taker][key]
    return chance


# Number of high-PRA (hard-to-match) patients inside a loop.
def count_high_pra(cycle, graph):
    return sum(1 for pair in cycle if graph.nodes[pair]["patient_pra"] == "high")


# How "good" a loop is, used by both the optimizer and greedy.
#   mode="count":    value = number of transplants (loop length)
#   mode="expected": value = loop length x chance the loop succeeds
# Plus a fairness bonus: fairness_weight for each high-PRA patient in the loop.
def cycle_value(cycle, graph, mode="count", fairness_weight=0.0):
    if mode == "count":
        value = len(cycle)
    else:
        value = len(cycle) * cycle_success_chance(cycle, graph)
    value += fairness_weight * count_high_pra(cycle, graph)
    return value


# Step 5: picks the BEST set of loops using integer programming (PuLP + free CBC solver).
# One yes/no variable per loop. Rule: each pair can be in at most one chosen loop.
# Goal: make the total value of chosen loops as big as possible.
def solve_optimal(pairs_df, cycles, graph, mode="count", fairness_weight=0.0):
    if not cycles:
        return []
    problem = pulp.LpProblem("kidney_exchange", pulp.LpMaximize)

    # One yes/no (0 or 1) variable per loop: 1 = we choose this loop.
    choose = [pulp.LpVariable(f"cycle_{k}", cat="Binary") for k in range(len(cycles))]

    # Goal: total value of the chosen loops.
    problem += pulp.lpSum(
        cycle_value(c, graph, mode, fairness_weight) * choose[k] for k, c in enumerate(cycles)
    )

    # Rule: each pair appears in at most one chosen loop (a donor has only one kidney to give).
    loops_of_pair = {pair_id: [] for pair_id in pairs_df["pair_id"]}
    for k, c in enumerate(cycles):
        for pair_id in c:
            loops_of_pair[pair_id].append(choose[k])
    for pair_id, loop_vars in loops_of_pair.items():
        if loop_vars:
            problem += pulp.lpSum(loop_vars) <= 1

    problem.solve(pulp.PULP_CBC_CMD(msg=False))
    return [c for k, c in enumerate(cycles) if choose[k].value() > 0.5]


# Step 6: simple baseline. Sort loops from best to worst value,
# then take each loop if none of its pairs is already used.
def solve_greedy(cycles, graph, mode="count", fairness_weight=0.0):
    ranked = sorted(cycles, key=lambda c: cycle_value(c, graph, mode, fairness_weight), reverse=True)
    used = set()
    chosen = []
    for c in ranked:
        if not any(pair in used for pair in c):
            chosen.append(c)
            used.update(c)
    return chosen


# Step 7: the results for a set of chosen loops.
def summarize(chosen_cycles, graph):
    return {
        "transplants": sum(len(c) for c in chosen_cycles),
        "expected_successful": round(sum(len(c) * cycle_success_chance(c, graph) for c in chosen_cycles), 2),
        "high_pra_helped": sum(count_high_pra(c, graph) for c in chosen_cycles),
        "chosen_cycles": chosen_cycles,
    }


# Step 8a: REPLAY TEST. Pretends the chosen loops really happen, n_sims times,
# using the TRUE hidden rule (not the ML guess). Each transplant succeeds or fails by a weighted coin.
# Same rule as the optimizer: a loop counts only if ALL its transplants succeed.
# Returns the average number of actually successful transplants.
def replay_test(chosen_cycles, graph, n_sims=1000, seed=0):
    rng = np.random.default_rng(seed)
    total = np.zeros(n_sims)
    for cycle in chosen_cycles:
        true_chances = np.array([graph[g][t]["true_prob"] for g, t in cycle_arrows(cycle)])
        coin_flips = rng.random((n_sims, len(cycle))) < true_chances   # one row per simulation
        loop_worked = coin_flips.all(axis=1)                             # True if every transplant worked
        total += loop_worked * len(cycle)
    return float(total.mean())


# Step 8b: runs the replay test on many different random exchanges (one per seed).
# For each seed: new pairs + new history -> train model -> choose loops in "count" and "expected" mode
# -> replay both choices 1000 times with the true rule.
def run_replay_experiment(n_seeds=20, n_pairs=60, max_len=3, n_sims=1000):
    rows = []
    for seed in range(n_seeds):
        pairs = make_pairs(n_pairs, seed=seed)
        history = make_match_history(2000, seed=1000 + seed)
        model, _, _ = train_success_model(history, seed=seed)
        graph = build_graph(pairs, model, seed=seed)
        cycles = find_cycles(graph, max_len)
        row = {"seed": seed}
        for mode in ["count", "expected"]:
            chosen = solve_optimal(pairs, cycles, graph, mode=mode)
            row[f"{mode}_planned_transplants"] = summarize(chosen, graph)["transplants"]
            row[f"{mode}_real_successful"] = round(replay_test(chosen, graph, n_sims, seed), 2)
        rows.append(row)
    return pd.DataFrame(rows)


# When run as "python model.py": compare the two ML models, run the replay test,
# and save both results to the results/ folder (the app and README read them from there).
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    _, best_name, model_results = train_success_model(make_match_history(2000, seed=0))
    model_results["always_say_success"] = round(make_match_history(2000, seed=0)["success"].mean(), 3)
    model_results.to_csv("results/model_comparison.csv", index=False)
    print(model_results.to_string(index=False))
    print("Best model (by ROC AUC):", best_name)

    replay = run_replay_experiment()
    replay.to_csv("results/replay.csv", index=False)
    print(replay.to_string(index=False))
    for mode in ["count", "expected"]:
        col = replay[f"{mode}_real_successful"]
        print(f"{mode:9} real successful transplants: average {col.mean():.2f}, range {col.min():.2f} - {col.max():.2f}")
