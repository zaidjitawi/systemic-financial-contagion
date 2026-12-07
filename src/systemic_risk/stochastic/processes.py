r"""Correlated stochastic asset-value shocks.

State variables (METHODOLOGY.md §8): a vector of log-values

* one common factor per SHOCKED external asset class k (marketable prices and
  illiquid loan-book valuation factors), and
* one idiosyncratic factor per bank i (applied to that bank's illiquid book).

Baseline: correlated geometric Brownian motion, exact discretisation over
horizon T:

.. math::  \log\frac{V_T}{V_0} = (\mu - \tfrac12\sigma^2)T + \sigma\sqrt T\,Z,\qquad Z\sim N(0, C)

with :math:`dW_a dW_b = C_{ab}dt`. Correlated normals are produced by the
Cholesky factor of C (after PSD validation and, if needed, Higham's nearest
correlation matrix).

Heavy-tailed alternatives with the SAME mean and covariance of log returns
(so differences in tail risk are attributable to tail shape, not variance):

* ``student_t``: multivariate t, :math:`Z_t = Z\sqrt{(\nu-2)/W}`, :math:`W\sim\chi^2_\nu`;
* ``jump``: Merton (1976) jump diffusion with common Poisson jump arrivals
  (intensity :math:`\lambda_J`) and class-specific normal jump sizes; the
  diffusion variance is reduced so total variance is unchanged;
* ``regime``: two-regime mixture - with probability :math:`\pi` a stress
  regime with volatility multiplier m and correlations pulled towards one;
  calm-regime volatility is scaled so the mixture variance equals the baseline.

These are real-world (physical, P-measure) dynamics for risk measurement;
no risk-neutral drift adjustment is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- matrices
def is_psd(C: np.ndarray, tol: float = 1e-10) -> bool:
    return bool(np.min(np.linalg.eigvalsh((C + C.T) / 2)) >= -tol)


def nearest_correlation(A: np.ndarray, max_iter: int = 200, tol: float = 1e-10) -> np.ndarray:
    """Higham (2002) alternating projections: nearest correlation matrix in Frobenius norm."""
    Y = (A + A.T) / 2
    dS = np.zeros_like(Y)
    for _ in range(max_iter):
        R = Y - dS
        w, V = np.linalg.eigh(R)
        X = (V * np.maximum(w, 0)) @ V.T
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        if np.linalg.norm(Y_new - Y, "fro") < tol:
            Y = Y_new
            break
        Y = Y_new
    return Y


def safe_cholesky(C: np.ndarray, jitter: float = 1e-12) -> tuple[np.ndarray, dict]:
    """Cholesky factor with documented regularisation if C is not numerically PD."""
    info = {"regularised": False, "min_eig": float(np.min(np.linalg.eigvalsh(C)))}
    try:
        return np.linalg.cholesky(C), info
    except np.linalg.LinAlgError:
        C2 = nearest_correlation(C)
        info["regularised"] = True
        k = 0
        while True:
            try:
                return np.linalg.cholesky(C2 + jitter * 10**k * np.eye(len(C))), info
            except np.linalg.LinAlgError:
                k += 1
                if k > 8:
                    raise


def shrink_correlation(C: np.ndarray, w: float) -> np.ndarray:
    """Convex combination with the all-ones matrix (stress correlation): (1-w) C + w 11^T."""
    out = (1 - w) * C + w * np.ones_like(C)
    np.fill_diagonal(out, 1.0)
    return out


# --------------------------------------------------------------------------- model
@dataclass
class ShockModel:
    """Joint model for class factors and bank idiosyncratic factors.

    Parameters are in ANNUAL units; ``horizon`` in years.
    ``class_names`` lists the shocked classes in the order of mu/sigma; classes of
    the system not listed (e.g. cash, other) get multiplier 1.
    """

    class_names: list[str]
    mu: np.ndarray  # (k,) annual drift of class log-values (P-measure)
    sigma: np.ndarray  # (k,) annual vol
    bank_sigma: np.ndarray  # (n,) idiosyncratic annual vol of loan books
    corr: np.ndarray  # (k + n, k + n) correlation of [class factors, bank factors]
    horizon: float = 1.0
    dist: str = "gaussian"  # gaussian | student_t | jump | regime
    nu: float = 4.0
    jump_intensity: float = 0.1  # per year
    jump_mean: np.ndarray | None = None  # (k,) mean log jump size per class
    jump_sd: np.ndarray | None = None
    regime_prob: float = 0.1
    regime_vol_mult: float = 2.5
    regime_corr_shift: float = 0.5
    mean_shift: np.ndarray | None = None  # (k,) scenario shift in log-return mean over the horizon
    bank_mu: np.ndarray | None = None  # (n,) drift of idiosyncratic factor
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, float)
        self.sigma = np.asarray(self.sigma, float)
        self.bank_sigma = np.asarray(self.bank_sigma, float)
        self.corr = np.asarray(self.corr, float)
        d = len(self.mu) + len(self.bank_sigma)
        if self.corr.shape != (d, d):
            raise ValueError(f"corr must be ({d},{d})")
        if not np.allclose(np.diag(self.corr), 1.0):
            raise ValueError("correlation matrix must have unit diagonal")
        if not np.allclose(self.corr, self.corr.T):
            raise ValueError("correlation matrix must be symmetric")
        self.chol, self.chol_info = safe_cholesky(self.corr)

    @property
    def dim(self) -> int:
        return len(self.mu) + len(self.bank_sigma)

    @property
    def vols(self) -> np.ndarray:
        return np.concatenate([self.sigma, self.bank_sigma])

    @property
    def drifts(self) -> np.ndarray:
        bm = np.zeros(len(self.bank_sigma)) if self.bank_mu is None else np.asarray(self.bank_mu, float)
        return np.concatenate([self.mu, bm])

    def covariance(self) -> np.ndarray:
        s = self.vols * np.sqrt(self.horizon)
        return self.corr * np.outer(s, s)

    def sample_log_returns(self, S: int, rng: np.random.Generator) -> np.ndarray:
        """(S, k+n) log-returns over the horizon with mean (mu - sigma^2/2)T (+ shift)."""
        T = self.horizon
        vol = self.vols * np.sqrt(T)
        mean = (self.drifts - 0.5 * self.vols**2) * T
        if self.mean_shift is not None:
            mean[: len(self.mu)] += np.asarray(self.mean_shift, float)
        Z = rng.standard_normal((S, self.dim)) @ self.chol.T
        if self.dist == "gaussian":
            X = Z * vol
        elif self.dist == "student_t":
            if self.nu <= 2:
                raise ValueError("nu must exceed 2 for finite variance")
            W = rng.chisquare(self.nu, size=(S, 1))
            X = Z * np.sqrt((self.nu - 2) / W) * vol
        elif self.dist == "jump":
            k = len(self.mu)
            jm = np.zeros(k) if self.jump_mean is None else np.asarray(self.jump_mean, float)
            js = 0.5 * self.sigma if self.jump_sd is None else np.asarray(self.jump_sd, float)
            lamT = self.jump_intensity * T
            jump_var = lamT * (jm**2 + js**2)  # Var of compound Poisson sum = lamT * E[J^2]
            diff_var = vol[:k] ** 2 - jump_var
            if np.any(diff_var < 0):
                raise ValueError("jump variance exceeds total variance; reduce intensity or jump sizes")
            N = rng.poisson(lamT, size=(S, 1))
            J = N * jm + np.sqrt(N) * rng.standard_normal((S, k)) * js
            X = Z * vol
            X[:, :k] = Z[:, :k] * np.sqrt(diff_var) + (J - lamT * jm)  # centred: same mean of log return
        elif self.dist == "regime":
            k = len(self.mu)
            m = self.regime_vol_mult
            calm_scale = 1.0 / np.sqrt(1 - self.regime_prob + self.regime_prob * m**2)
            Cs = shrink_correlation(self.corr, self.regime_corr_shift)
            Ls, _ = safe_cholesky(Cs)
            stress = rng.random(S) < self.regime_prob
            Zs = rng.standard_normal((S, self.dim)) @ Ls.T
            X = np.where(stress[:, None], Zs * vol * m * calm_scale, Z * vol * calm_scale)
            _ = k
        else:
            raise ValueError(f"unknown distribution {self.dist!r}")
        return mean + X

    def sample(self, S: int, rng: np.random.Generator, system_classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Gross multipliers: (S, K_system) class multipliers and (S, n) bank multipliers."""
        X = self.sample_log_returns(S, rng)
        k = len(self.mu)
        G = np.ones((S, len(system_classes)))
        for j, name in enumerate(self.class_names):
            G[:, system_classes.index(name)] = np.exp(X[:, j])
        B = np.exp(X[:, k:])
        return G, B

    def with_(self, **changes) -> ShockModel:
        from dataclasses import replace

        return replace(self, **changes)


def one_factor_corr(d: int, rho: float) -> np.ndarray:
    C = np.full((d, d), rho)
    np.fill_diagonal(C, 1.0)
    return C
