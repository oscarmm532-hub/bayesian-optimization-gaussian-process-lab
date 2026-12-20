fig2, (ax_b, ax_r) = plt.subplots(
      2, 1, figsize=(5.8, 5.4), dpi=150, sharex=True, layout="constrained"
  )

  ax_b.axhline(res["global_opt_y"], color="#111827", linestyle=":", linewidth=1.3, label="Global Optimum")
  ax_b.plot(iters, res["bo_best_hist"], marker="o", markersize=4, linewidth=2.2, color="#2563eb", label="Bayesian Optimization")
  ax_b.plot(iters, res["rs_best_hist"], marker="s", markersize=3.5, linewidth=1.9, linestyle="--", color="#dc2626", label="Random Search")
  ax_b.set_ylabel("Best Observed f(x)")
  ax_b.set_title("Incumbent Convergence", fontsize=10.2, fontweight="bold")
  ax_b.legend(fontsize=8.0, loc="lower right")
  ax_b.grid(True, linestyle="--", alpha=0.35)

  bo_reg_safe = np.maximum(np.nan_to_num(res["bo_regret"], nan=1e-4), 1e-4)
  rs_reg_safe = np.maximum(np.nan_to_num(res["rs_regret"], nan=1e-4), 1e-4)
  ax_r.plot(iters, bo_reg_safe, marker="o", markersize=4, linewidth=2.2, color="#2563eb", label="BO Regret")
  ax_r.plot(iters, rs_reg_safe, marker="s", markersize=3.5, linewidth=1.9, linestyle="--", color="#dc2626", label="Random Search Regret")
  ax_r.set_xlabel("BO Iteration")
  ax_r.set_ylabel("Simple Regret (log scale)")
  ax_r.set_yscale("log")
  y_max = float(max(np.max(bo_reg_safe), np.max(rs_reg_safe), 1e-2))
  ax_r.set_ylim(5e-5, y_max * 2.5)
  ax_r.legend(fontsize=8.0, loc="upper right")
  ax_r.grid(True, linestyle="--", alpha=0.35)

  st.pyplot(fig2)
  plt.close(fig2)
