import numpy as np
from scipy.linalg import cho_factor, cho_solve


def rbf_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float, variance: float) -> np.ndarray:
  """Kernel RBF (Squared Exponential) isotrópico."""
  d = np.abs(x1[:, None] - x2[None, :])
  return variance * np.exp(-0.5 * (d / max(length_scale, 1e-6)) ** 2)


def matern52_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float, variance: float) -> np.ndarray:
  """Kernel Matérn 5/2 (funciones dos veces diferenciables)."""
  d = np.abs(x1[:, None] - x2[None, :])
  s = np.sqrt(5.0) * d / max(length_scale, 1e-6)
  return variance * (1.0 + s + (s**2) / 3.0) * np.exp(-s)


class GaussianProcess1D:
  """Regresor de Proceso Gaussiano 1D desde cero con descomposición de Cholesky estable."""

  def __init__(
      self,
      kernel: str = "matern52",
      length_scale: float = 0.22,
      variance: float = 1.0,
      noise_var: float = 1e-4,
  ):
    self.kernel_name = kernel
    self.length_scale = length_scale
    self.variance = variance
    self.noise_var = noise_var
    self.x_train_: np.ndarray | None = None
    self.y_train_: np.ndarray | None = None
    self.c_and_lower_ = None
    self.alpha_: np.ndarray | None = None

  def _cov(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    if self.kernel_name == "rbf":
      return rbf_kernel(x1, x2, self.length_scale, self.variance)
    return matern52_kernel(x1, x2, self.length_scale, self.variance)

  def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcess1D":
    self.x_train_ = np.asarray(X, dtype=float).ravel()
    self.y_train_ = np.asarray(y, dtype=float).ravel()
    n = len(self.x_train_)

    K = self._cov(self.x_train_, self.x_train_)
    K[np.diag_indices(n)] += self.noise_var + 1e-6

    self.c_and_lower_ = cho_factor(K, lower=True)
    self.alpha_ = cho_solve(self.c_and_lower_, self.y_train_)
    return self

  def predict(self, X_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retorna media posterior mu(x) y desviación estándar epistémica sigma(x)."""
    if self.x_train_ is None or self.alpha_ is None or self.c_and_lower_ is None:
      raise RuntimeError("GaussianProcess1D must be fitted before calling predict().")

    xq = np.asarray(X_query, dtype=float).ravel()
    K_s = self._cov(self.x_train_, xq)
    mu = K_s.T @ self.alpha_

    v = cho_solve(self.c_and_lower_, K_s)
    diag_prior = np.full(len(xq), self.variance, dtype=float)
    var = np.maximum(diag_prior - np.sum(K_s * v, axis=0), 1e-10)
    return mu, np.sqrt(var)
