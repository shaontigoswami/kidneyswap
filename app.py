"""
app.py - the KidneySwap web page (Streamlit).

Run with:  streamlit run app.py

Tabs:
  1. Match today   - choose settings, see the network and Greedy vs Optimal
  2. Proof         - replay test results (saved by "python model.py")
  3. Digital twin  - 12-month policy comparison (saved by "python twin.py")
  4. Customer      - who would use this and why

Simulated data. Educational demo. Not a medical tool.
"""

import os

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import make_match_history, make_pairs
from model import (build_graph, cycle_arrows, find_cycles, replay_test, solve_greedy, solve_optimal,
                   summarize, train_success_model)
from twin import summarize_twin

# Colours (a tested colour-blind-safe palette).
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
PRA_COLORS = {"low": "#84b9f3", "medium": "#2370cd", "high": "#0e3d7e"}  # light -> dark blue

NOTE = "Simulated data. Educational demo. Not a medical tool."

st.set_page_config(page_title="KidneySwap", layout="wide")


# Trains the ML models once and keeps them in memory (so the page stays fast).
@st.cache_resource
def get_model():
    return train_success_model(make_match_history(2000, seed=0))


# Draws the network: dots = pairs (colour = PRA), gray lines = possible donations,
# orange arrows = the donations in the chosen swap loops.
def draw_network(graph, chosen_cycles):
    pos = nx.spring_layout(graph, seed=1)
    fig = go.Figure()

    # All possible donations as thin gray lines (one trace; None breaks the line between arrows).
    xs, ys = [], []
    for i, j in graph.edges:
        xs += [pos[i][0], pos[j][0], None]
        ys += [pos[i][1], pos[j][1], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=GRAY, width=0.5),
                             opacity=0.35, hoverinfo="skip", name="possible donation"))

    # Chosen donations as orange arrows.
    for cycle in chosen_cycles:
        for i, j in cycle_arrows(cycle):
            fig.add_annotation(x=pos[j][0], y=pos[j][1], ax=pos[i][0], ay=pos[i][1],
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowsize=1.2, arrowwidth=2, arrowcolor=ORANGE, standoff=6)

    # Dots, one trace per PRA level so the legend explains the colours.
    for level, color in PRA_COLORS.items():
        nodes = [n for n in graph.nodes if graph.nodes[n]["patient_pra"] == level]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
            marker=dict(size=11, color=color, line=dict(color="white", width=1.5)),
            name=f"PRA {level}",
            text=[f"pair {n}<br>patient blood {graph.nodes[n]['patient_blood']}, "
                  f"donor blood {graph.nodes[n]['donor_blood']}<br>PRA {level}" for n in nodes],
            hoverinfo="text"))

    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=ORANGE, width=2),
                             name="chosen donation"))
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=-0.02))
    return fig


st.title("KidneySwap")
st.caption("Kidney exchange matching with machine learning, optimization and a fairness slider.")
st.warning(NOTE)

# ---------------- Sidebar settings ----------------
st.sidebar.header("Settings")
n_pairs = st.sidebar.slider("Number of pairs", 20, 100, 60)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
max_len = st.sidebar.radio("Max loop length", [2, 3], index=1)
mode = st.sidebar.radio("Mode", ["count", "expected"], index=1,
                        help="count = most transplants. expected = most transplants that are likely to succeed.")
fairness = st.sidebar.slider("Fairness weight (extra priority for high-PRA patients)", 0.0, 2.0, 0.0, 0.1)

tab_match, tab_proof, tab_twin, tab_customer = st.tabs(["Match today", "Proof", "Digital twin", "Customer"])

# ---------------- Tab 1: Match today ----------------
with tab_match:
    model, model_name, model_results = get_model()
    pairs = make_pairs(n_pairs, seed=int(seed))
    graph = build_graph(pairs, model, seed=int(seed))
    cycles = find_cycles(graph, max_len)
    greedy = solve_greedy(cycles, graph, mode, fairness)
    optimal = solve_optimal(pairs, cycles, graph, mode, fairness)

    c1, c2, c3 = st.columns(3)
    c1.metric("Pairs", n_pairs)
    c2.metric("Possible donations", graph.number_of_edges())
    c3.metric("Possible swap loops", len(cycles))

    st.subheader("Network (orange = chosen by the optimal method)")
    st.plotly_chart(draw_network(graph, optimal), width="stretch")

    st.subheader("Greedy vs Optimal")
    rows = []
    for name, chosen in [("Greedy", greedy), ("Optimal", optimal)]:
        s = summarize(chosen, graph)
        rows.append({"method": name, "transplants": s["transplants"],
                     "expected successful (ML)": s["expected_successful"],
                     "real successful (replay, true rule)": round(replay_test(chosen, graph), 2),
                     "high-PRA patients helped": s["high_pra_helped"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A loop counts as successful only if every transplant in it succeeds. "
               "'Real successful' replays the chosen loops 1000 times using the hidden true rule.")

    st.subheader("ML model (tested on 500 past matches it never saw)")
    st.dataframe(model_results, hide_index=True)
    st.write(f"Used for matching: **{model_name}** (higher ROC AUC = better at ranking good matches above bad ones).")

    with st.expander("How it works"):
        st.markdown("""
1. **Pairs.** Each patient has a willing donor, but they do not match (blood type or tissue).
2. **ML.** A model learned from past transplants predicts the chance each new donation succeeds.
3. **Graph.** Arrow from pair A to pair B = A's donor can give to B's patient.
4. **Loops.** Swaps happen in loops of 2 or 3 pairs (A gives to B, B gives back to A).
5. **Optimize.** A solver picks loops so no pair is used twice and the total value is largest.
   *count* = most transplants. *expected* = most transplants that are likely to succeed.
6. **Fairness.** The slider adds a bonus for each hard-to-match (high-PRA) patient helped.
7. **Greedy** is the simple baseline: take the best loop, then the next one that does not clash.
""")

# ---------------- Tab 2: Proof (replay test) ----------------
with tab_proof:
    st.subheader("Replay test: does 'expected' mode really give more successful transplants?")
    st.write("For 20 different random exchanges (60 pairs each), we chose loops in *count* mode and in "
             "*expected* mode, then replayed each choice 1000 times using the **true hidden rule** "
             "(not the ML guess).")
    if os.path.exists("results/replay.csv"):
        replay = pd.read_csv("results/replay.csv")
        summary = pd.DataFrame({
            "mode": ["count", "expected"],
            "planned transplants (avg)": [replay["count_planned_transplants"].mean(),
                                          replay["expected_planned_transplants"].mean()],
            "real successful (avg)": [replay["count_real_successful"].mean(),
                                      replay["expected_real_successful"].mean()],
            "real successful (min)": [replay["count_real_successful"].min(),
                                      replay["expected_real_successful"].min()],
            "real successful (max)": [replay["count_real_successful"].max(),
                                      replay["expected_real_successful"].max()],
        }).round(2)
        st.dataframe(summary, hide_index=True)
        wins = int((replay["expected_real_successful"] > replay["count_real_successful"]).sum())
        st.write(f"Expected mode gave more real successful transplants in **{wins} of {len(replay)}** exchanges.")

        fig = go.Figure()
        fig.add_bar(x=replay["seed"], y=replay["count_real_successful"], name="count mode", marker_color=BLUE)
        fig.add_bar(x=replay["seed"], y=replay["expected_real_successful"], name="expected mode", marker_color=ORANGE)
        fig.update_layout(barmode="group", height=380, xaxis_title="exchange (seed)",
                          yaxis_title="real successful transplants", legend=dict(orientation="h", y=1.1),
                          margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Run `python model.py` to create results/replay.csv.")

# ---------------- Tab 3: Digital twin ----------------
with tab_twin:
    st.subheader("Digital twin: 12 months of a kidney exchange programme")
    st.write("Start with 30 waiting pairs. Each month about 8 new pairs arrive and about 3% of waiting pairs "
             "drop out. The true hidden rule decides if each chosen loop works; failed loops return to the pool. "
             "Averaged over 10 random worlds.")
    if os.path.exists("results/twin.csv"):
        twin_summary = summarize_twin(pd.read_csv("results/twin.csv"))
        fig = go.Figure(go.Bar(
            x=twin_summary["policy"], y=twin_summary["real_successful"], marker_color=BLUE,
            error_y=dict(type="data", symmetric=False,
                         array=twin_summary["real_successful_max"] - twin_summary["real_successful"],
                         arrayminus=twin_summary["real_successful"] - twin_summary["real_successful_min"]),
            hovertemplate="%{x}<br>average %{y}<extra></extra>"))
        fig.update_layout(height=380, yaxis_title="real successful transplants in 12 months",
                          margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.caption("Bar = average over 10 seeds. Line = lowest to highest seed.")
        st.dataframe(twin_summary, hide_index=True, width="stretch")
    else:
        st.info("Run `python twin.py` to create results/twin.csv.")

# ---------------- Tab 4: Customer ----------------
with tab_customer:
    st.subheader("Who is the customer?")
    st.markdown("""
**Hospital transplant coordinators** who run (or join) a paired kidney exchange programme.

**Their pain**
- Many patients have a willing donor who does not match.
- Finding good swaps by hand is slow, and the number of possible loops grows very fast.
- Some planned swaps fall apart, and hard-to-match (high-PRA) patients wait the longest.

**Three checks**
1. **Useful?** Yes. It finds more swaps than a simple greedy method, can favour swaps that are more
   likely to succeed, and makes the trade-off with fairness visible.
2. **Buildable?** Yes as a demo (this app). A real tool would need real hospital data, real lab tests
   (crossmatch, HLA typing), medical review and regulatory approval.
3. **Who pays?** Usually national or regional transplant programmes, or hospital networks,
   since they run the exchange for many hospitals together.
""")

st.divider()
st.caption(NOTE + " Inspired by Abraham, Blum & Sandholm, ACM EC 2007.")
