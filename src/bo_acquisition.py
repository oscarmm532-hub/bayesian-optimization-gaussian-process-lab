from gp_surrogate import GaussianProcess1D
import numpy as np
from scipy.stats import norm


def black_box_objective(x: np.ndarray) -> np.ndarray:
  """Función black-box multimodal (a maximizar) en el dominio [0, 1]."""
  x = np.asarray(x, dtype=float)
  return (
      np.sin(10.5 * x) * np.exp(-0.8 * x)
      + 0.75 * np.cos(17.0 * x - 0.6) * (x + 0.15)
      - 0.35 * ((x - 0.72) ** 2)
  )


def compute_acquisition(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_y: float,
    kind: str = "ei",
    xi: float = 0.02,
    kappa: float = 2.0,
) -> np.ndarray:
  """Evalúa funciones de adquisición: Expected Improvement (EI), UCB o Probability of Improvement (PI)."""
  sigma_safe = np.maximum(sigma, 1e-9)

  if kind == "ucb":
    return mu + kappa * sigma_safe

  improvement = mu - best_y - xi
  z = improvement / sigma_safe

  if kind == "pi":
    return norm.cdf(z)

  # Expected Improvement (EI)
  return improvement * norm.cdf(z) + sigma_safe * norm.pdf(z)


def run_bayesian_optimization(
    n_init: int = 3,
    n_iters: int = 12,
    kernel: str = "matern52",
    acq_kind: str = "ei",
    length_scale: float = 0.14,
    xi: float = 0.02,
    kappa: float = 2.0,
    noise_std: float = 0.02,
    seed: int = 42,
) -> dict:
  """Ejecuta Optimización Bayesiana secuencial y la compara frente a Random Search."""
  rng = np.random.default_rng(seed)
  x_grid = np.linspace(0.0, 1.0, 400)
  y_true = black_box_objective(x_grid)
  global_opt_y = float(np.max(y_true))
  global_opt_x = float(x_grid[int(np.argmax(y_true))])

  # Puntos iniciales compartidos para comparación justa
  x_init = rng.uniform(0.02, 0.98, size=n_init)
  y_init = black_box_objective(x_init) + rng.normal(0.0, noise_std, size=n_init)

  x_obs = list(x_init)
  y_obs = list(y_init)
  bo_best_hist = [float(np.max(y_obs))]

  gp = GaussianProcess1D(
      kernel=kernel,
      length_scale=length_scale,
      variance=1.0,
      noise_var=max(noise_std**2, 1e-5),
  )

  for _ in range(n_iters):
    gp.fit(np.array(x_obs), np.array(y_obs))
    mu, sigma = gp.predict(x_grid)
    best_curr = float(np.max(y_obs))
    acq_vals = compute_acquisition(mu, sigma, best_curr, kind=acq_kind, xi=xi, kappa=kappa)

    # Evitar repetir exactamente el mismo punto ya muestreado
    for xo in x_obs:
      close_mask = np.abs(x_grid - xo) < 0.008
      acq_vals[close_mask] = -1e9

    next_x = float(x_grid[int(np.argmax(acq_vals))])
    next_y = float(black_box_objective(next_x) + rng.normal(0.0, noise_std))
    x_obs.append(next_x)
    y_obs.append(next_y)
    bo_best_hist.append(float(np.max(y_obs)))

  # Ajuste final sobre todas las observaciones para graficar
  gp.fit(np.array(x_obs), np.array(y_obs))
  mu_final, sigma_final = gp.predict(x_grid)
  acq_final = compute_acquisition(
      mu_final, sigma_final, float(np.max(y_obs)), kind=acq_kind, xi=xi, kappa=kappa
  )

  # Baseline: Random Search con el mismo presupuesto total
  rng_rs = np.random.default_rng(seed + 100)
  x_rs = np.concatenate([x_init, rng_rs.uniform(0.0, 1.0, size=n_iters)])
  y_rs = np.concatenate([
      y_init,
      black_box_objective(x_rs[n_init:]) + rng_rs.normal(0.0, noise_std, size=n_iters),
  ])
  rs_best_hist = [float(np.max(y_rs[: n_init + i])) for i in range(n_iters + 1)]

  bo_regret = global_opt_y - np.array(bo_best_hist)
  rs_regret = global_opt_y - np.array(rs_best_hist)

  return {
      "x_grid": x_grid,
      "y_true": y_true,
      "global_opt_x": global_opt_x,
      "global_opt_y": global_opt_y,
      "x_obs": np.array(x_obs),
      "y_obs": np.array(y_obs),
      "mu_final": mu_final,
      "sigma_final": sigma_final,
      "acq_final": acq_final,
      "bo_best_hist": np.array(bo_best_hist),
      "rs_best_hist": np.array(rs_best_hist),
      "bo_regret": bo_regret,
      "rs_regret": rs_regret,
      "n_init": n_init,
  }
