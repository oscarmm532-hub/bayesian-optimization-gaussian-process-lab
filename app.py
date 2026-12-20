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
bo_reg_arr = np.maximum(0.0, np.nan_to_num(res["bo_regret"], nan=0.0))
rs_reg_arr = np.maximum(0.0, np.nan_to_num(res["rs_regret"], nan=0.0))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Global Optimum f(x*)", f"{res['global_opt_y']:.3f}", delta=f"at x = {res['global_opt_x']:.3f}")
m2.metric("BO Best Found", f"{best_bo:.3f}", delta=f"{best_bo - best_rs:+.3f} vs Random")
m3.metric("BO Simple Regret", f"{float(bo_reg_arr[-1]):.4f}")
m4.metric("Random Search Regret", f"{float(rs_reg_arr[-1]):.4f}")

col_gp, col_conv = st.columns([1.2, 0.9])

with col_gp:
  st.subheader("1. Gaussian Process Posterior & Next Acquisition")
  fig1, (ax_top, ax_bot) = plt.subplots(
      2,
      1,
      figsize=(7.2, 5.4),
      dpi=120,
      sharex=True,
      gridspec_kw={"height_ratios": [2.2, 1.0]},
  )
  xg = res["x_grid"]
  mu = res["mu_final"]
  sig = res["sigma_final"]

  ax_top.plot(xg, res["y_true"], color="#111827", linestyle="--", linewidth=1.6, label="True Objective f(x)")
  ax_top.plot(xg, mu, color="#2563eb", linewidth=2.2, label="GP Posterior Mean μ(x)")
  ax_top.fill_between(xg, mu - 1.96 * sig, mu + 1.96 * sig, color="#2563eb", alpha=0.18, label="95% Confidence Band")
  ax_top.scatter(
      res["x_obs"][: res["n_init"]],
      res["y_obs"][: res["n_init"]],
      color="#f59e0b",
      edgecolor="#111827",
      s=55,
      zorder=5,
      label="Initial Samples",
  )
  ax_top.scatter(
      res["x_obs"][res["n_init"] :],
      res["y_obs"][res["n_init"] :],
      color="#dc2626",
      edgecolor="#111827",
      s=55,
      zorder=6,
      label="BO Queries",
  )
  ax_top.set_ylabel("Objective Value f(x)")
  ax_top.set_title(f"GP Surrogate ({kernel.upper()}) after {n_iters} BO Iterations", fontsize=10.4, fontweight="bold")
  ax_top.legend(fontsize=7.8, loc="lower left", ncol=2)
  ax_top.grid(True, linestyle="--", alpha=0.35)

  ax_bot.plot(xg, res["acq_final"], color="#10b981", linewidth=2.1, label=f"Acquisition ({acq_kind.upper()})")
  ax_bot.fill_between(xg, res["acq_final"], color="#10b981", alpha=0.16)
  next_idx = int(np.argmax(res["acq_final"]))
  ax_bot.axvline(xg[next_idx], color="#dc2626", linestyle=":", linewidth=1.5, label=f"Next Peak x = {xg[next_idx]:.3f}")
  ax_bot.set_xlabel("Input Domain x")
  ax_bot.set_ylabel("α(x)")
  ax_bot.legend(fontsize=7.8, loc="upper right")
  ax_bot.grid(True, linestyle="--", alpha=0.35)

  fig1.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.10, hspace=0.14)
  st.pyplot(fig1)
  plt.close(fig1)

with col_conv:
  st.subheader("2. Best Value & Simple Regret vs. Random Search")
  iters = np.arange(0, n_iters + 1)
  fig2, (ax_b, ax_r) = plt.subplots(2, 1, figsize=(5.8, 5.4), dpi=120, sharex=True)

  ax_b.axhline(res["global_opt_y"], color="#111827", linestyle=":", linewidth=1.3, label="Global Optimum")
  ax_b.plot(iters, res["bo_best_hist"], marker="o", markersize=4, linewidth=2.2, color="#2563eb", label="Bayesian Optimization")
  ax_b.plot(iters, res["rs_best_hist"], marker="s", markersize=3.5, linewidth=1.9, linestyle="--", color="#dc2626", label="Random Search")
  ax_b.set_ylabel("Best Observed f(x)")
  ax_b.set_title("Incumbent Convergence", fontsize=10.2, fontweight="bold")
  ax_b.legend(fontsize=8.0, loc="lower right")
  ax_b.grid(True, linestyle="--", alpha=0.35)

  bo_reg_safe = np.maximum(bo_reg_arr, 1e-4)
  rs_reg_safe = np.maximum(rs_reg_arr, 1e-4)
  ax_r.plot(iters, bo_reg_safe, marker="o", markersize=4, linewidth=2.2, color="#2563eb", label="BO Regret")
  ax_r.plot(iters, rs_reg_safe, marker="s", markersize=3.5, linewidth=1.9, linestyle="--", color="#dc2626", label="Random Search Regret")
  ax_r.set_xlabel("BO Iteration")
  ax_r.set_ylabel("Simple Regret (log scale)")
  ax_r.set_yscale("log")
  y_max = float(max(np.max(bo_reg_safe), np.max(rs_reg_safe), 1e-2))
  ax_r.set_ylim(5e-5, y_max * 2.5)
  ax_r.legend(fontsize=8.0, loc="upper right")
  ax_r.grid(True, linestyle="--", alpha=0.35)

  fig2.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.10, hspace=0.16)
  st.pyplot(fig2)
  plt.close(fig2)
