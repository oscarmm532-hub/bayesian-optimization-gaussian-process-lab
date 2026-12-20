import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from bo_acquisition import run_bayesian_optimization

st.set_page_config(
    page_title="Bayesian Optimization & GP Surrogate Lab",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Bayesian Optimization & Gaussian Process Surrogate Lab")
st.markdown(
    "Interactive black-box optimization engine built from scratch with **Python**, **NumPy**,"
    " **SciPy**, **Matplotlib**, and **Streamlit** featuring **Cholesky Gaussian Processes**,"
    " **Expected Improvement (EI)**, **UCB**, **PI**, and simple-regret benchmarks vs. **Random Search**."
)

with st.sidebar:
  st.header("Surrogate & Acquisition Controls")
  kernel = st.selectbox("GP Kernel", ["matern52", "rbf"], index=0)
  acq_kind = st.selectbox(
      "Acquisition Function",
      options=[
          ("Expected Improvement (EI)", "ei"),
          ("Upper Confidence Bound (UCB)", "ucb"),
          ("Probability of Improvement (PI)", "pi"),
      ],
      format_func=lambda x: x[0],
  )[1]
  n_iters = st.slider("BO Iterations (Budget)", 5, 25, 12, 1)
  length_scale = st.slider("Kernel Length-Scale (ℓ)", 0.06, 0.35, 0.14, 0.02)
  if acq_kind == "ucb":
    kappa = st.slider("Exploration Weight (κ)", 0.5, 4.0, 2.0, 0.25)
    xi = 0.02
  else:
    xi = st.slider("Exploration Margin (ξ)", 0.0, 0.15, 0.02, 0.01)
    kappa = 2.0
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

res = run_bayesian_optimization(
    n_init=3,
    n_iters=n_iters,
    kernel=kernel,
    acq_kind=acq_kind,
    length_scale=length_scale,
    xi=xi,
    kappa=kappa,
    seed=int(seed),
)

best_bo = float(res["bo_best_hist"][-1])
best_rs = float(res["rs_best_hist"][-1])
final_regret_bo = float(res["bo_regret"][-1])
final_regret_rs = float(res["rs_regret"][-1])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Global Optimum f(x*)", f"{res['global_opt_y']:.3f}", delta=f"at x = {res['global_opt_x']:.3f}")
m2.metric("BO Best Found", f"{best_bo:.3f}", delta=f"{best_bo - best_rs:+.3f} vs Random")
m3.metric("BO Simple Regret", f"{final_regret_bo:.4f}")
m4.metric("Random Search Regret", f"{final_regret_rs:.4f}")

col_gp, col_conv = st.columns([1.2, 0.9])

with col_gp:
  st.subheader("1. Gaussian Process Posterior & Next Acquisition")
  fig1, (ax_top, ax_bot) = plt.subplots(
      2,
      1,
      figsize=(7.2, 5.4),
      dpi=150,
      sharex=True,
      gridspec_kw={"height_ratios": [2.2, 1.0]},
      layout="constrained",
  )
  xg = res["x_grid"]
  mu = res["mu_final"]
  sig = res["sigma_final"]

  ax_top.plot(xg, res["y_true"], color="#111827", linestyle="--", linewidth=1.6, label="True Objective f(x)")
  ax_top.plot(xg, mu, color="#2563eb", linewidth=2.2, label="GP Posterior Mean μ(x)")
ax_top.fill_between(xg, mu - 1.96 * sig, mu + 1.96 * sig, color="#2563eb", alpha=0.18, label="95% Confidence Band")
