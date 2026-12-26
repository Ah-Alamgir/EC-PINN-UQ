"""
Electrochemically Constrained Physics-Informed Residual Network with
Locally-Weighted Out-of-Cell Split-Conformal Uncertainty Quantification (EC-PINN-UQ)
and fair, properly-trained baselines (Ridge, HistGBR, GPR [Gaussian & Split-CP],
SVR [Homo & Adaptive Split-CP], minibatch BiLSTM, minibatch total-derivative
Single-Regime PINN) plus comprehensive unconfounded ablations.

Key Rigor Upgrades (v2):
  1. Zero early-stopping leakage into conformal calibration: all cross-fitted
     sub-models train with fixed-budget CosineAnnealingLR without peeking at `S_k`.
  2. Properly trained neural baselines: minibatch AdamW (batch_size=128) giving
     BiLSTM (60 epochs) and total-derivative Single-Regime PINN (80 epochs)
     hundreds to >1,000 gradient updates (vs. 34/52 full-batch steps previously).
  3. Fair kernel & tree baselines: HistGradientBoostingRegressor (GBDT),
     larger-cap GPR (600 pts full / 450 pts CV) with BOTH analytical Gaussian CI
     and Split-Conformal CI, and SVR with BOTH Homo-CP and Adaptive-CP.
  4. Full unconfounded component ablations: w/o Two-Regime ODE, w/o Knee ODE,
     w/o IC Derivative, w/o Nystrom RBF, w/o IRLS Warm-Start, w/o Gated SiLU,
     w/o Ensemble Blend, and w/o Adaptive Conformal.
  5. Dual thermodynamic consistency metrics: collocation partial-derivative TVR
     AND on-manifold physical perturbation TVR_phys (recomputing XJTU
     `P_IC = CC_Q / (CC_Q + CV_Q)` consistently when perturbing `CC_Q`).

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import warnings
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=ConvergenceWarning)
torch.set_num_threads(4)

CONF_LEVELS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99)


def set_deterministic_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_robust_scaler(X_src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit source-only median and robust IQR/SD dispersion on training cells only."""
    mu = np.median(X_src, axis=0, keepdims=True)
    iqr = np.percentile(X_src, 75, axis=0, keepdims=True) - np.percentile(X_src, 25, axis=0, keepdims=True)
    std = np.std(X_src, axis=0, keepdims=True)
    sd = np.maximum(np.maximum(std, iqr / 1.349), 1e-3)
    return mu.astype(np.float32), sd.astype(np.float32)


def transform_features(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """
    Smooth C^infinity standardization of electrochemical covariates (cols 0..D-2)
    with bounded tanh soft-clipping at +/-3.5 sigma, preserving causal scaled cycle
    index n_tilde clipped to [0.0, 2.5] in column D-1.
    """
    Z = ((X - mu) / sd).astype(np.float32)
    Z[:, :-1] = 3.5 * np.tanh(Z[:, :-1] / 3.5)
    Z[:, -1] = np.clip(X[:, -1].astype(np.float32), 0.0, 2.5)
    return Z


def compute_causal_tangent(Z: np.ndarray, norm_cycles: np.ndarray, lag: int = 4) -> np.ndarray:
    """
    Strictly causal backward finite-difference trajectory tangent dZ / d(n_tilde)
    using only past cycles [max(0, k - lag), k] (zero future lookahead).
    """
    N, D = Z.shape
    out = np.zeros((N, D), dtype=np.float32)
    for k in range(N):
        k0 = max(0, k - lag)
        if k == k0:
            out[k, -1] = 1.0
        else:
            dn = max(float(norm_cycles[k] - norm_cycles[k0]), 1e-3)
            out[k] = np.clip((Z[k] - Z[k0]) / dn, -12.0, 12.0)
    return out


def compute_source_empirical_rate(y: np.ndarray, norm_cycles: np.ndarray, half_win: int = 4) -> np.ndarray:
    """Compute smoothed empirical fade rate r_emp = max(0, -dy / d(n_tilde)) on source training cells."""
    N = len(y)
    idx0 = np.maximum(0, np.arange(N) - half_win)
    idx1 = np.minimum(N - 1, np.arange(N) + half_win)
    dn = np.maximum(norm_cycles[idx1] - norm_cycles[idx0], 1e-3)
    rate = -(y[idx1] - y[idx0]) / dn
    return np.clip(rate, 0.0, 80.0).astype(np.float32)


def split_cells_groups(n_cells: int, max_groups: int = 4) -> list[np.ndarray]:
    """Deterministically partition `n_cells` source cells into cell-disjoint groups."""
    k = min(max_groups, n_cells)
    return [g for g in np.array_split(np.arange(n_cells), k) if len(g) > 0]


def _finite_sample_cp_intervals(
    y_pred: np.ndarray,
    cal_scores: np.ndarray,
    confidence_levels=CONF_LEVELS,
    test_scale: np.ndarray | None = None,
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Standard finite-sample split-conformal intervals without heuristic inflation."""
    m_cal = len(cal_scores)
    iv = {}
    for conf in confidence_levels:
        q_lvl = min(1.0, float(np.ceil((m_cal + 1) * conf) / m_cal))
        q_val = float(np.quantile(cal_scores, q_lvl))
        hw = q_val if test_scale is None else q_val * test_scale
        iv[conf] = (y_pred - hw, y_pred + hw)
    return iv


def compute_tvr_collocation(
    predict_fn,
    X_test: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    n_draws: int = 4,
    seed: int = 123,
) -> float:
    """
    Evaluate collocation partial-derivative Thermodynamic Violation Rate (TVR, %):
    fraction of perturbed partial-charging collocation points around unseen test cycles
    where d(SOH_hat) / d(P_IC) < 0 (holding other features fixed).
    """
    rng = np.random.RandomState(seed)
    X_rep = np.repeat(X_test, n_draws, axis=0).astype(np.float64)
    noise = rng.normal(0.0, 0.22, size=X_rep.shape) * sd
    noise[:, -1] = 0.0
    X_col = X_rep + noise
    delta = 0.05 * float(sd[0, 0])
    X_plus = X_col.copy()
    X_minus = X_col.copy()
    X_plus[:, 0] += delta
    X_minus[:, 0] -= delta
    dy = predict_fn(X_plus) - predict_fn(X_minus)
    return float(np.mean(dy < -1e-5) * 100.0)


def compute_tvr_physical(
    predict_fn,
    X_test: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    n_draws: int = 4,
    seed: int = 123,
) -> float:
    """
    Evaluate ON-MANIFOLD physical monotonicity violation rate (TVR_phys, %):
      - For NASA LCO (D=9): identical to collocation d(SOH_hat)/d(P_IC) < 0 since
        P_IC = max(dQ/dV) is measured directly from the IC curve.
      - For XJTU NCM523 (D=18): perturb `cc_q` (col 5) by +/-delta at fixed `cv_q`
        (col 13) and CONSISTENTLY recompute `ic_index` (col 0) = cc_q / (cc_q + cv_q)
        on-manifold, verifying whether increasing CC charge accessibility lowers SOH_hat.
    """
    if X_test.shape[1] != 18:
        return compute_tvr_collocation(predict_fn, X_test, mu, sd, n_draws=n_draws, seed=seed)

    rng = np.random.RandomState(seed)
    X_rep = np.repeat(X_test, n_draws, axis=0).astype(np.float64)
    noise = rng.normal(0.0, 0.22, size=X_rep.shape) * sd
    noise[:, -1] = 0.0
    X_col = X_rep + noise
    cc_idx, cv_idx = 5, 13
    delta_cc = 0.05 * float(sd[0, cc_idx])

    X_plus = X_col.copy()
    X_minus = X_col.copy()
    X_plus[:, cc_idx] = np.clip(X_col[:, cc_idx] + delta_cc, 1e-4, None)
    X_minus[:, cc_idx] = np.clip(X_col[:, cc_idx] - delta_cc, 1e-4, None)
    cv_pos = np.clip(X_col[:, cv_idx], 0.0, None)
    X_plus[:, cv_idx] = cv_pos
    X_minus[:, cv_idx] = cv_pos
    X_plus[:, 0] = X_plus[:, cc_idx] / (X_plus[:, cc_idx] + cv_pos + 1e-6)
    X_minus[:, 0] = X_minus[:, cc_idx] / (X_minus[:, cc_idx] + cv_pos + 1e-6)

    dy = predict_fn(X_plus) - predict_fn(X_minus)
    return float(np.mean(dy < -1e-5) * 100.0)


def _compute_nonparam_scale(
    X_in: np.ndarray,
    y_pred: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    Z_ref: np.ndarray,
) -> np.ndarray:
    """
    Model-agnostic causal locally-weighted conformal scale (slope + kNN leverage)
    for fair comparison against EC-PINN-UQ on kernel baselines (e.g., SVR).
    """
    Z = transform_features(X_in, mu, sd)
    N = len(y_pred)
    slope = np.zeros(N, dtype=np.float32)
    for k in range(N):
        k0 = max(0, k - 4)
        if k > k0:
            dn = max(float(Z[k, -1] - Z[k0, -1]), 1e-3)
            slope[k] = np.clip(abs(float(y_pred[k] - y_pred[k0])) / dn, 0.0, 45.0)
    dmat = np.linalg.norm(Z[:, None, :] - Z_ref[None, :, :], axis=2)
    k_nn = min(5, dmat.shape[1])
    knn_dist = np.mean(np.partition(dmat, k_nn - 1, axis=1)[:, :k_nn], axis=1)
    return (0.20 + 0.034 * slope + 0.22 * knn_dist).astype(np.float32)


class GatedSiLUBlock(nn.Module):
    """Pre-LayerNorm Gated SiLU Residual Block (C^infinity smooth for 2nd-order AD)."""

    def __init__(self, dim: int, dropout: float = 0.01):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_feat = nn.Linear(dim, dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        return h + self.drop(torch.sigmoid(self.fc_gate(z)) * F.silu(self.fc_feat(z)))


class ECPINNNet(nn.Module):
    """
    Electrochemically Constrained Physics-Informed Residual Network (`EC-PINN-UQ`):
      y_hat(z) = mu_y + sigma_y * [
          b_0 + w_ec^T z_ec
          - w_sei * psi_SEI(n_tilde; beta)
          - w_knee * psi_knee(xi_knee; kappa, gamma)
          + w_rbf^T phi_RBF(z)
          + w_out^T h_2(z_tilde) + b_out
      ]
    Supports clean toggling of every architectural component for unconfounded ablations.
    """

    def __init__(
        self,
        input_dim: int,
        y_mu: float,
        y_sd: float,
        hidden_dim: int = 48,
        num_blocks: int = 2,
        use_ode_prior: bool = True,
        use_knee: bool = True,
        use_rbf: bool = True,
        use_silu: bool = True,
        n_rbf: int = 280,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.ec_dim = input_dim - 1
        self.hidden_dim = hidden_dim
        self.use_ode_prior = use_ode_prior
        self.use_knee = use_knee and use_ode_prior
        self.use_rbf = use_rbf and (n_rbf > 0)
        self.use_silu = use_silu
        self.n_rbf = n_rbf if self.use_rbf else 0
        self.n_phys = (2 if self.use_knee else 1) if self.use_ode_prior else 0

        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))

        # Learnable electrochemical relevance gate g_rel = sigmoid(eta) for neural residual & modulator
        self.rel_logit = nn.Parameter(torch.full((self.ec_dim,), 2.944, dtype=torch.float32))

        # Mechanistic Two-Regime SEI + Polarization-Coupled Knee ODE parameters
        self.theta_beta = nn.Parameter(torch.tensor(0.10))
        self.theta_kappa = nn.Parameter(torch.tensor(2.20))
        self.theta_gamma = nn.Parameter(torch.tensor(-0.10))
        self.theta_nknee = nn.Parameter(torch.tensor(0.40))

        self.ec_mod = nn.Sequential(
            nn.Linear(self.ec_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 8),
            nn.Tanh(),
        )
        self.v_nknee = nn.Linear(8, 1, bias=False)
        self.v_alpha1 = nn.Linear(8, 1, bias=False)
        self.v_alpha2 = nn.Linear(8, 1, bias=False)
        self.theta_alpha1 = nn.Parameter(torch.tensor(0.30))
        self.theta_alpha2 = nn.Parameter(torch.tensor(-1.20))

        # Joint linear + physics-basis + Nystrom RKHS manifold head
        self.basis_linear = nn.Linear(self.ec_dim + self.n_phys + self.n_rbf, 1)
        if self.n_rbf > 0:
            self.register_buffer("rbf_centers", torch.zeros(self.n_rbf, input_dim))
            self.register_buffer("rbf_gamma", torch.tensor(0.10))
            self.register_buffer("K_cc", torch.eye(self.n_rbf))
        else:
            self.register_buffer("rbf_centers", torch.zeros(0, input_dim))
            self.register_buffer("rbf_gamma", torch.tensor(0.10))
            self.register_buffer("K_cc", torch.zeros(0, 0))
        self.register_buffer("reg_phys_diag", torch.full((max(self.n_phys, 0),), 0.35))

        # Smooth C^infinity Gated SiLU Residual Network
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([GatedSiLUBlock(hidden_dim, dropout=0.01) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(hidden_dim, 1)

        # Detached out-of-cell residual-dispersion head r_omega > 0
        self.unc_head = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                gain = 0.02 if ("out_proj" in name or "v_" in name) else 0.40
                nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def gated_inputs(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_rel = torch.sigmoid(self.rel_logit)
        z_ec_g = z[:, :-1] * g_rel
        n_tilde = z[:, -1:]
        z_full_g = torch.cat([z_ec_g, n_tilde], dim=1)
        return z_ec_g, n_tilde, z_full_g

    def phys_basis_and_rate(
        self,
        z_ec: torch.Tensor,
        z_ec_g: torch.Tensor,
        n_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_ode_prior:
            empty_basis = z_ec.new_zeros((z_ec.shape[0], 0))
            zero_rate = z_ec.new_zeros((z_ec.shape[0], 1))
            return empty_basis, zero_rate

        m = self.ec_mod(z_ec_g)
        beta = 0.25 + 0.65 * torch.sigmoid(self.theta_beta)
        eps0 = 0.015
        n_pos = F.softplus(n_tilde * 20.0) / 20.0 + eps0

        psi_sei = torch.pow(n_pos, beta) - (eps0 ** beta)
        alpha1 = F.softplus(self.theta_alpha1 + self.v_alpha1(m))
        r_sei = alpha1 * beta * torch.pow(n_pos, beta - 1.0)

        if not self.use_knee:
            return psi_sei, self.y_sd * r_sei

        kappa = 2.0 + F.softplus(self.theta_kappa)
        gamma = 0.50 * torch.sigmoid(self.theta_gamma)
        n_knee = 0.30 + 0.65 * torch.sigmoid(self.theta_nknee + self.v_nknee(m))
        xi_knee = 0.45 * (-z_ec[:, 0:1]) + 0.55 * n_pos - n_knee
        accel = torch.exp(gamma * torch.tanh(xi_knee))

        psi_knee = (1.0 / kappa) * F.softplus(kappa * xi_knee) * accel
        alpha2 = F.softplus(self.theta_alpha2 + self.v_alpha2(m))
        r_knee = alpha2 * torch.sigmoid(kappa * xi_knee) * accel
        return torch.cat([psi_sei, psi_knee], dim=1), self.y_sd * (r_sei + r_knee)

    def rbf_features(self, z: torch.Tensor) -> torch.Tensor:
        if self.n_rbf == 0:
            return z.new_zeros((z.shape[0], 0))
        diff = z[:, None, :] - self.rbf_centers[None, :, :]
        dist_sq = torch.sum(diff * diff, dim=-1)
        return torch.exp(-self.rbf_gamma * dist_sq)

    def rkhs_penalty(self) -> torch.Tensor:
        i0 = self.ec_dim + self.n_phys
        w_e = self.basis_linear.weight[:, :self.ec_dim]
        pen = 2.5 * torch.sum(w_e ** 2)
        if self.n_phys > 0:
            w_p = self.basis_linear.weight[:, self.ec_dim:i0]
            pen = pen + torch.sum(self.reg_phys_diag * (w_p.squeeze(0) ** 2))
        if self.n_rbf > 0:
            w_r = self.basis_linear.weight[:, i0:]
            pen = pen + (w_r @ self.K_cc @ w_r.T).squeeze()
        return pen

    def prefit_ode_and_warmstart(
        self,
        Z_t: torch.Tensor,
        y_t: torch.Tensor,
        rate_t: torch.Tensor,
        rate_scale: float,
        lam_rkhs: float = 0.18,
        use_irls: bool = True,
    ) -> None:
        if self.use_ode_prior:
            ode_params = [self.theta_beta, self.theta_alpha1, *self.ec_mod.parameters(), *self.v_alpha1.parameters()]
            if self.use_knee:
                ode_params.extend([
                    self.theta_kappa, self.theta_gamma, self.theta_nknee,
                    self.theta_alpha2, *self.v_nknee.parameters(), *self.v_alpha2.parameters(),
                ])
            opt_p = torch.optim.Adam(ode_params, lr=2.0e-2)
            for _ in range(70):
                z_ec_g, n_tilde, _ = self.gated_inputs(Z_t)
                _, r_ode = self.phys_basis_and_rate(Z_t[:, :-1], z_ec_g, n_tilde)
                loss_p = torch.mean(((r_ode - rate_t) / rate_scale) ** 2)
                if self.use_knee:
                    loss_p = loss_p + 3e-3 * (F.softplus(self.theta_alpha2) ** 2)
                opt_p.zero_grad()
                loss_p.backward()
                opt_p.step()

        with torch.no_grad():
            if self.n_rbf > 0:
                r_idx = torch.linspace(0, len(Z_t) - 1, self.n_rbf).long()
                self.rbf_centers.copy_(Z_t[r_idx])
                var_z = float(torch.clamp(torch.var(Z_t, unbiased=False), min=0.10).item())
                gam_scale = 1.0 / (self.input_dim * var_z)
                self.rbf_gamma.fill_(gam_scale)

                c64 = self.rbf_centers.double()
                K_cc64 = (
                    torch.exp(-gam_scale * torch.sum((c64[:, None, :] - c64[None, :, :]) ** 2, dim=-1))
                    + 1e-4 * torch.eye(self.n_rbf, dtype=torch.float64)
                )
                self.K_cc.copy_(K_cc64.float())
            else:
                K_cc64 = None

            if not use_irls:
                nn.init.normal_(self.basis_linear.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.basis_linear.bias)
                if self.n_phys > 0:
                    self.basis_linear.weight[:, self.ec_dim : self.ec_dim + self.n_phys].abs_()
                nn.init.zeros_(self.out_proj.weight)
                nn.init.zeros_(self.out_proj.bias)
                return

            y64 = ((y_t - self.y_mu) / self.y_sd).double()
            z_ec_g, n_tilde, _ = self.gated_inputs(Z_t)
            psi_phys, _ = self.phys_basis_and_rate(Z_t[:, :-1], z_ec_g, n_tilde)
            phi_rbf = self.rbf_features(Z_t)
            ones = torch.ones((len(Z_t), 1), dtype=torch.float64)
            parts = [Z_t[:, :-1].double()]
            if self.n_phys > 0:
                parts.append(-psi_phys.double())
            if self.n_rbf > 0:
                parts.append(phi_rbf.double())
            parts.append(ones)
            Phi = torch.cat(parts, dim=1)
            P_dim = Phi.shape[1]
            i0 = self.ec_dim + self.n_phys

            reg = 1e-5 * torch.eye(P_dim, dtype=torch.float64)
            for d_col in range(self.ec_dim):
                reg[d_col, d_col] = 2.5 * lam_rkhs
            for p_idx in range(self.n_phys):
                reg[self.ec_dim + p_idx, self.ec_dim + p_idx] = 0.35 * lam_rkhs
            if self.n_rbf > 0 and K_cc64 is not None:
                reg[i0:-1, i0:-1] = lam_rkhs * K_cc64

            delta_h = 0.055
            w_obs = torch.ones((len(Z_t), 1), dtype=torch.float64)
            w_sol = torch.zeros((P_dim, 1), dtype=torch.float64)
            for _ in range(6):
                Aw = Phi * w_obs
                w_sol = torch.linalg.solve(Phi.T @ Aw + reg, Aw.T @ y64)
                for p_col in range(self.ec_dim, i0):
                    w_sol[p_col, 0] = torch.clamp(w_sol[p_col, 0], min=0.0)
                res = torch.abs(y64 - Phi @ w_sol)
                w_obs = 1.0 / torch.sqrt(1.0 + (res / delta_h) ** 2)

            self.basis_linear.weight.copy_(w_sol[:-1, 0].float().unsqueeze(0))
            self.basis_linear.bias.copy_(w_sol[-1].float())
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward_features(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_ec_g, n_tilde, z_full_g = self.gated_inputs(z)
        psi_phys, ode_rate = self.phys_basis_and_rate(z[:, :-1], z_ec_g, n_tilde)
        phi_rbf = self.rbf_features(z)
        parts = [z[:, :-1]]
        if self.n_phys > 0:
            parts.append(-psi_phys)
        if self.n_rbf > 0:
            parts.append(phi_rbf)
        design = torch.cat(parts, dim=1)
        base_norm = self.basis_linear(design)

        if self.use_silu:
            h = F.silu(self.in_proj(z_full_g))
            for blk in self.blocks:
                h = blk(h)
            y_norm_pred = base_norm + self.out_proj(h)
        else:
            h = z.new_zeros((z.shape[0], self.hidden_dim))
            y_norm_pred = base_norm
        soh_pred = self.y_mu + self.y_sd * y_norm_pred
        return soh_pred, h, ode_rate

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        soh_pred, _, _ = self.forward_features(z)
        return soh_pred

    def predict_sigma_raw(self, z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, h, _ = self.forward_features(z)
            inp = torch.cat([h.detach(), z], dim=1)
            return F.softplus(self.unc_head(inp)).squeeze(-1)

    def get_learned_ode_summary(self, Z_ref: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            if not self.use_ode_prior:
                return {
                    "beta_sei": 0.0, "kappa_knee": 0.0, "gamma_accel": 0.0,
                    "n_knee_mean": 1.0, "alpha1_mean": 0.0, "alpha2_mean": 0.0,
                }
            z_ec_g, _, _ = self.gated_inputs(Z_ref)
            m = self.ec_mod(z_ec_g)
            beta = float((0.25 + 0.65 * torch.sigmoid(self.theta_beta)).item())
            kappa = float((2.0 + F.softplus(self.theta_kappa)).item()) if self.use_knee else 0.0
            gamma = float((0.50 * torch.sigmoid(self.theta_gamma)).item()) if self.use_knee else 0.0
            nknee = float(torch.mean(0.30 + 0.65 * torch.sigmoid(self.theta_nknee + self.v_nknee(m))).item()) if self.use_knee else 1.0
            a1 = float(torch.mean(F.softplus(self.theta_alpha1 + self.v_alpha1(m))).item())
            a2 = float(torch.mean(F.softplus(self.theta_alpha2 + self.v_alpha2(m))).item()) if self.use_knee else 0.0
        return {
            "beta_sei": beta,
            "kappa_knee": kappa,
            "gamma_accel": gamma,
            "n_knee_mean": nknee,
            "alpha1_mean": a1,
            "alpha2_mean": a2,
        }


class ECPINNTrainer:
    """
    Out-of-Cell Cross-Validated Trainer for `EC-PINN-UQ` and all unconfounded ablations.
    Uses fixed-budget CosineAnnealingLR with ZERO peeking at held-out calibration group `S_k`,
    preserving strict out-of-cell exchangeability of calibration residuals.
    """

    def __init__(
        self,
        use_ode_prior: bool = True,
        use_knee_ode: bool = True,
        use_ic_deriv: bool = True,
        use_rbf: bool = True,
        use_irls: bool = True,
        use_silu: bool = True,
        use_ensemble: bool = True,
        lambda_ode: float = 0.018,
        lambda_ic: float = 0.60,
        tau_ic: float = 0.032,
        lam_rkhs: float = 0.18,
        hidden_dim: int = 48,
        epochs: int = 34,
        seed: int = 42,
    ):
        self.use_ode_prior = use_ode_prior
        self.use_knee_ode = use_knee_ode and use_ode_prior
        self.use_ic_deriv = use_ic_deriv
        self.use_rbf = use_rbf
        self.use_irls = use_irls
        self.use_silu = use_silu
        self.use_ensemble = use_ensemble
        self.lambda_ode = lambda_ode
        self.lambda_ic = lambda_ic
        self.tau_ic = tau_ic
        self.lam_rkhs = lam_rkhs
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.seed = seed

    def _fit_single_net(
        self,
        train_cells: list[dict],
        epochs_override: int | None = None,
        seed_offset: int = 0,
    ) -> tuple[ECPINNNet, np.ndarray, np.ndarray]:
        set_deterministic_seed(self.seed + seed_offset)
        X_tr_raw = np.concatenate([c["X"] for c in train_cells], axis=0)
        mu, sd = fit_robust_scaler(X_tr_raw)

        Z_list, y_list, dZ_list, rate_list = [], [], [], []
        for c in train_cells:
            Z = transform_features(c["X"], mu, sd)
            y_soh = c["y"].astype(np.float32).reshape(-1, 1)
            dZ_dn = compute_causal_tangent(Z, Z[:, -1], lag=4)
            emp_rate = compute_source_empirical_rate(c["y"].astype(np.float32), Z[:, -1]).reshape(-1, 1)
            Z_list.append(Z)
            y_list.append(y_soh)
            dZ_list.append(dZ_dn)
            rate_list.append(emp_rate)

        Z_t = torch.tensor(np.concatenate(Z_list, axis=0), dtype=torch.float32)
        y_t = torch.tensor(np.concatenate(y_list, axis=0), dtype=torch.float32)
        dZ_t = torch.tensor(np.concatenate(dZ_list, axis=0), dtype=torch.float32)
        rate_t = torch.tensor(np.concatenate(rate_list, axis=0), dtype=torch.float32)

        y_mu = float(torch.mean(y_t).item())
        y_sd = float(max(torch.std(y_t).item(), 1.5))
        rate_scale = float(max(np.percentile(rate_t.numpy(), 85), 5.0))

        n_rbf = min(280, len(Z_t)) if self.use_rbf else 0
        net = ECPINNNet(
            input_dim=X_tr_raw.shape[1],
            y_mu=y_mu,
            y_sd=y_sd,
            hidden_dim=self.hidden_dim,
            num_blocks=2,
            use_ode_prior=self.use_ode_prior,
            use_knee=self.use_knee_ode,
            use_rbf=self.use_rbf,
            use_silu=self.use_silu,
            n_rbf=n_rbf,
        )
        net.prefit_ode_and_warmstart(
            Z_t, y_t, rate_t, rate_scale=rate_scale, lam_rkhs=self.lam_rkhs, use_irls=self.use_irls
        )

        head_params = [net.basis_linear.weight, net.basis_linear.bias]
        body_params = [
            p for name, p in net.named_parameters()
            if ("basis_linear" not in name and "unc_head" not in name and p.requires_grad)
        ]
        # Pure-Adam (`w/o IRLS`) uses a slightly higher epoch count? No — strictly identical
        # hyperparameters across ablations for zero confounding!
        opt = torch.optim.Adam([
            {"params": head_params, "lr": 6.0e-3},
            {"params": body_params, "lr": 1.0e-3, "weight_decay": 2e-3},
        ])
        n_epochs = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=1.5e-4)
        B = len(Z_t)
        delta_h = 0.055

        for _ in range(n_epochs):
            net.train()
            ub = net(Z_t)
            err_norm = (ub - y_t) / y_sd
            loss_huber = torch.mean(delta_h * (torch.sqrt(delta_h ** 2 + err_norm ** 2) - delta_h))
            loss_rkhs = (0.5 * self.lam_rkhs / B) * net.rkhs_penalty()
            loss = loss_huber + loss_rkhs

            if self.use_ode_prior or self.use_ic_deriv:
                m_phys = min(140, B)
                p_sub = torch.randint(0, B, (m_phys,))
                z_obs_sub = Z_t[p_sub]
                dz_sub = dZ_t[p_sub]
                emp_r_sub = rate_t[p_sub]

                if self.use_ic_deriv:
                    noise = 0.25 * torch.randn_like(z_obs_sub)
                    noise[:, -1] = 0.0
                    z_col = z_obs_sub + noise
                    z_joint = torch.cat([z_obs_sub, z_col], dim=0).detach().requires_grad_(True)
                    u_joint, _, ode_joint = net.forward_features(z_joint)
                    g_joint = grad(u_joint.sum(), z_joint, create_graph=True)[0]
                    g_obs = g_joint[:m_phys]
                    ode_sub = ode_joint[:m_phys]
                    loss_ic = torch.mean(F.relu(self.tau_ic - g_joint[:, 0] / y_sd) ** 2)
                    loss = loss + self.lambda_ic * loss_ic
                else:
                    z_req = z_obs_sub.detach().requires_grad_(True)
                    u_sub, _, ode_sub = net.forward_features(z_req)
                    g_obs = grad(u_sub.sum(), z_req, create_graph=True)[0]

                if self.use_ode_prior:
                    du_dn = torch.sum(g_obs * dz_sub, dim=1, keepdim=True)
                    loss_ode = (
                        torch.mean(((du_dn + ode_sub) / rate_scale) ** 2)
                        + 0.5 * torch.mean(((ode_sub - emp_r_sub) / rate_scale) ** 2)
                    )
                    loss = loss + self.lambda_ode * loss_ode

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + body_params, 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_col in range(net.ec_dim, net.ec_dim + net.n_phys):
                    net.basis_linear.weight[0, p_col].clamp_(min=0.0)

        net.eval()
        return net, mu, sd

    def _compute_sub_scale(
        self,
        net: ECPINNNet,
        mu: np.ndarray,
        sd: np.ndarray,
        Z_ref: np.ndarray,
        X_raw: np.ndarray,
        use_r_head: bool = False,
    ) -> np.ndarray:
        """Fold-symmetric strictly causal conformal scale."""
        Z = transform_features(X_raw, mu, sd)
        dZ_dn = compute_causal_tangent(Z, Z[:, -1], lag=4)
        zt = torch.tensor(Z, dtype=torch.float32, requires_grad=True)
        ut = net(zt)
        gz = grad(ut.sum(), zt, create_graph=False)[0].detach().numpy()
        du_dn_abs = np.clip(np.abs(np.sum(gz * dZ_dn, axis=1)), 0.0, 45.0)

        r_h = net.predict_sigma_raw(torch.tensor(Z, dtype=torch.float32)).numpy() if use_r_head else 0.0
        dmat = np.linalg.norm(Z[:, None, :] - Z_ref[None, :, :], axis=2)
        k_nn = min(5, dmat.shape[1])
        knn_dist = np.mean(np.partition(dmat, k_nn - 1, axis=1)[:, :k_nn], axis=1)
        return (0.20 + 0.48 * r_h + 0.034 * du_dn_abs + 0.22 * knn_dist).astype(np.float32)

    def fit_and_predict_fold(
        self,
        source_cells: list[dict],
        test_cells_list: list[dict],
        confidence_levels=CONF_LEVELS,
    ) -> list[dict]:
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        sub_models: list[tuple[ECPINNNet, np.ndarray, np.ndarray, np.ndarray]] = []
        cal_records: list[tuple[np.ndarray, np.ndarray, int]] = []

        if len(groups) >= 2:
            for kf, hold_idx in enumerate(groups):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                # ZERO peeking at cal_sub (`S_k`) during training!
                snet, smu, ssd = self._fit_single_net(
                    tr_sub, epochs_override=self.epochs, seed_offset=100 + kf
                )
                X_tr_sub = np.concatenate([c["X"] for c in tr_sub], axis=0)
                Z_tr_sub = transform_features(X_tr_sub, smu, ssd)
                Z_ref_sub = (
                    Z_tr_sub[np.linspace(0, len(Z_tr_sub) - 1, 160, dtype=int)]
                    if len(Z_tr_sub) > 160
                    else Z_tr_sub
                )
                sub_models.append((snet, smu, ssd, Z_ref_sub))
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], smu, ssd)
                    with torch.no_grad():
                        yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
                    cal_records.append((c_cal["X"], np.abs(c_cal["y"] - yh), kf))
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            snet, smu, ssd = self._fit_single_net(
                [{"X": c0["X"][:nh], "y": c0["y"][:nh]}],
                epochs_override=self.epochs,
                seed_offset=101,
            )
            Z_ref_sub = transform_features(c0["X"][:nh], smu, ssd)
            sub_models.append((snet, smu, ssd, Z_ref_sub))
            Zc = transform_features(c0["X"][nh:], smu, ssd)
            with torch.no_grad():
                yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
            cal_records.append((c0["X"][nh:], np.abs(c0["y"][nh:] - yh), 0))

        # Fit full-source network for identical fixed epoch horizon
        fnet, fmu, fsd = self._fit_single_net(source_cells, epochs_override=self.epochs, seed_offset=0)

        # Fit detached residual-dispersion head r_omega strictly on out-of-fold-k residuals
        raw_abs_errs = np.concatenate([r[1] for r in cal_records], axis=0)
        for k, (snet_k, smu_k, ssd_k, _) in enumerate(sub_models):
            oof_k = [r for r in cal_records if r[2] != k] if len(sub_models) >= 2 else cal_records
            X_oof_k = np.concatenate([r[0] for r in oof_k], axis=0)
            target_unc_k = torch.tensor(
                np.concatenate([r[1] for r in oof_k], axis=0), dtype=torch.float32
            ).unsqueeze(-1)
            Z_oof_k = transform_features(X_oof_k, smu_k, ssd_k)
            with torch.no_grad():
                _, h_oof_k, _ = snet_k.forward_features(torch.tensor(Z_oof_k, dtype=torch.float32))
            inp_u = torch.cat([h_oof_k.detach(), torch.tensor(Z_oof_k, dtype=torch.float32)], dim=1)
            opt_u = torch.optim.Adam(snet_k.unc_head.parameters(), lr=6e-3, weight_decay=1e-3)
            snet_k.unc_head.train()
            for _ in range(36):
                pred_r = F.softplus(snet_k.unc_head(inp_u))
                loss_u = F.smooth_l1_loss(pred_r, target_unc_k, beta=0.25)
                opt_u.zero_grad()
                loss_u.backward()
                opt_u.step()
            snet_k.unc_head.eval()

        sigma_cal_parts = []
        for x_c, _, kf in cal_records:
            snet_k, smu_k, ssd_k, zref_k = sub_models[kf]
            sigma_cal_parts.append(self._compute_sub_scale(snet_k, smu_k, ssd_k, zref_k, x_c, use_r_head=True))
        sigma_cal = np.concatenate(sigma_cal_parts, axis=0)
        sig_floor = max(1e-2, 0.80 * float(np.median(sigma_cal)))

        adaptive_scores = raw_abs_errs / np.maximum(sigma_cal, sig_floor)
        homo_scores = raw_abs_errs

        X_src_all = np.concatenate([c["X"] for c in source_cells], axis=0)
        Zf_all = torch.tensor(transform_features(X_src_all, fmu, fsd), dtype=torch.float32)
        learned_params = fnet.get_learned_ode_summary(Zf_all)

        def _predict_raw(X_in: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                yf = fnet(torch.tensor(transform_features(X_in, fmu, fsd), dtype=torch.float32)).squeeze(-1).numpy()
                if not self.use_ensemble:
                    return np.clip(yf, 45.0, 104.0).astype(np.float32)
                ys = np.mean(
                    np.stack(
                        [
                            snet(torch.tensor(transform_features(X_in, smu, ssd), dtype=torch.float32)).squeeze(-1).numpy()
                            for snet, smu, ssd, _ in sub_models
                        ],
                        axis=0,
                    ),
                    axis=0,
                )
            return np.clip(0.75 * yf + 0.25 * ys, 45.0, 104.0).astype(np.float32)

        def _compute_test_scale(X_in: np.ndarray) -> np.ndarray:
            sub_sigs = [
                self._compute_sub_scale(snet_k, smu_k, ssd_k, zref_k, X_in, use_r_head=True)
                for snet_k, smu_k, ssd_k, zref_k in sub_models
            ]
            return np.maximum(np.mean(np.stack(sub_sigs, axis=0), axis=0), sig_floor).astype(np.float32)

        outputs = []
        for tc in test_cells_list:
            y_pred = _predict_raw(tc["X"])
            tvr_pct = compute_tvr_collocation(_predict_raw, tc["X"], fmu, fsd)
            tvr_phys_pct = compute_tvr_physical(_predict_raw, tc["X"], fmu, fsd)
            sigma_test = _compute_test_scale(tc["X"])
            iv_adap = _finite_sample_cp_intervals(y_pred, adaptive_scores, confidence_levels, test_scale=sigma_test)
            iv_homo = _finite_sample_cp_intervals(y_pred, homo_scores, confidence_levels, test_scale=None)
            outputs.append({
                "y_pred": y_pred,
                "intervals_adaptive": iv_adap,
                "intervals_homo": iv_homo,
                "learned_params": learned_params,
                "tvr_pct": tvr_pct,
                "tvr_phys_pct": tvr_phys_pct,
            })
        return outputs


# ==============================================================================
# BASELINE 0: L2-Regularized Ridge Regression (Linear Baseline)
# ==============================================================================
class RidgeTrainer:
    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha

    def _fit_ridge(self, cells_list: list[dict]):
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        mdl = Ridge(alpha=self.alpha)
        mdl.fit(transform_features(X_all, mu, sd), y_all)
        return mdl, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        scores = []
        if len(groups) >= 2:
            for hold_idx in groups:
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                mdl, smu, ssd = self._fit_ridge(tr_sub)
                for c_cal in cal_sub:
                    yh = mdl.predict(transform_features(c_cal["X"], smu, ssd))
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            mdl, smu, ssd = self._fit_ridge([{"X": c0["X"][:nh], "y": c0["y"][:nh]}])
            yh = mdl.predict(transform_features(c0["X"][nh:], smu, ssd))
            scores = np.abs(c0["y"][nh:] - yh)

        fmdl, fmu, fsd = self._fit_ridge(source_cells)
        pred_fn = lambda X_in: fmdl.predict(transform_features(X_in, fmu, fsd)).astype(np.float32)
        outputs = []
        for tc in test_cells_list:
            y_pred = pred_fn(tc["X"])
            tvr_pct = compute_tvr_collocation(pred_fn, tc["X"], fmu, fsd)
            tvr_phys_pct = compute_tvr_physical(pred_fn, tc["X"], fmu, fsd)
            iv = _finite_sample_cp_intervals(y_pred, scores, confidence_levels)
            outputs.append({"y_pred": y_pred, "intervals": iv, "tvr_pct": tvr_pct, "tvr_phys_pct": tvr_phys_pct})
        return outputs


# ==============================================================================
# BASELINE 1: Histogram Gradient-Boosted Trees (Modern Tabular GBDT Baseline)
# ==============================================================================
class HistGBRTrainer:
    def __init__(self, max_iter: int = 250, learning_rate: float = 0.05, max_depth: int = 4, seed: int = 42):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed

    def _fit_gbr(self, cells_list: list[dict], seed_offset: int = 0):
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        mdl = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=self.seed + seed_offset,
        )
        mdl.fit(transform_features(X_all, mu, sd), y_all)
        return mdl, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        scores = []
        if len(groups) >= 2:
            for kf, hold_idx in enumerate(groups):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                mdl, smu, ssd = self._fit_gbr(tr_sub, seed_offset=500 + kf)
                for c_cal in cal_sub:
                    yh = mdl.predict(transform_features(c_cal["X"], smu, ssd))
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            mdl, smu, ssd = self._fit_gbr([{"X": c0["X"][:nh], "y": c0["y"][:nh]}], seed_offset=501)
            yh = mdl.predict(transform_features(c0["X"][nh:], smu, ssd))
            scores = np.abs(c0["y"][nh:] - yh)

        fmdl, fmu, fsd = self._fit_gbr(source_cells, seed_offset=0)
        pred_fn = lambda X_in: np.clip(fmdl.predict(transform_features(X_in, fmu, fsd)), 45.0, 104.0).astype(np.float32)
        outputs = []
        for tc in test_cells_list:
            y_pred = pred_fn(tc["X"])
            tvr_pct = compute_tvr_collocation(pred_fn, tc["X"], fmu, fsd)
            tvr_phys_pct = compute_tvr_physical(pred_fn, tc["X"], fmu, fsd)
            iv = _finite_sample_cp_intervals(y_pred, scores, confidence_levels)
            outputs.append({"y_pred": y_pred, "intervals": iv, "tvr_pct": tvr_pct, "tvr_phys_pct": tvr_phys_pct})
        return outputs


# ==============================================================================
# BASELINE 2: Single-Regime PINN (Wang et al., Nature Communications 2024)
# Properly trained minibatch AdamW + exact total derivative + zero S_k leakage
# ==============================================================================
class SinAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class SingleRegimePINNNet(nn.Module):
    def __init__(self, input_dim: int, y_mu: float, y_sd: float, hidden_dim: int = 40):
        super().__init__()
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))
        self.solution_u = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            SinAct(),
            nn.Linear(hidden_dim, hidden_dim),
            SinAct(),
            nn.Linear(hidden_dim, 24),
            SinAct(),
            nn.Linear(24, 1),
        )
        self.dynamical_F = nn.Sequential(
            nn.Linear(2 * input_dim + 1, hidden_dim),
            SinAct(),
            nn.Linear(hidden_dim, 24),
            SinAct(),
            nn.Linear(24, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.65)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.y_mu + self.y_sd * self.solution_u(z)


class SingleRegimePINNTrainer:
    def __init__(self, epochs: int = 80, batch_size: int = 128, lr: float = 3.0e-3, seed: int = 42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _fit_net(
        self,
        train_cells: list[dict],
        epochs_override: int | None = None,
        seed_offset: int = 0,
    ):
        set_deterministic_seed(self.seed + seed_offset)
        X_all = np.concatenate([c["X"] for c in train_cells], axis=0)
        y_all_raw = np.concatenate([c["y"] for c in train_cells], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        y_mu, y_sd = float(np.mean(y_all_raw)), float(max(np.std(y_all_raw), 1.5))

        Z1_l, Z2_l, Y1_l, Y2_l, dZ1_l = [], [], [], [], []
        for c in train_cells:
            Z = transform_features(c["X"], mu, sd)
            dZ = compute_causal_tangent(Z, Z[:, -1], lag=4)
            Y = c["y"].astype(np.float32).reshape(-1, 1)
            if len(Z) > 1:
                Z1_l.append(Z[:-1])
                Z2_l.append(Z[1:])
                Y1_l.append(Y[:-1])
                Y2_l.append(Y[1:])
                dZ1_l.append(dZ[:-1])

        Z1_t = torch.tensor(np.concatenate(Z1_l, axis=0), dtype=torch.float32)
        Z2_t = torch.tensor(np.concatenate(Z2_l, axis=0), dtype=torch.float32)
        Y1_t = torch.tensor(np.concatenate(Y1_l, axis=0), dtype=torch.float32)
        Y2_t = torch.tensor(np.concatenate(Y2_l, axis=0), dtype=torch.float32)
        dZ1_t = torch.tensor(np.concatenate(dZ1_l, axis=0), dtype=torch.float32)

        net = SingleRegimePINNNet(input_dim=X_all.shape[1], y_mu=y_mu, y_sd=y_sd, hidden_dim=40)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-3)
        n_ep = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1), eta_min=2e-4)
        B = len(Z1_t)
        bs = min(self.batch_size, B)

        for _ in range(n_ep):
            net.train()
            perm = torch.randperm(B)
            for start in range(0, B, bs):
                idx = perm[start : start + bs]
                z1_b, z2_b = Z1_t[idx], Z2_t[idx]
                y1_b, y2_b = Y1_t[idx], Y2_t[idx]
                dz1_b = dZ1_t[idx]

                z1_req = z1_b.detach().requires_grad_(True)
                u1 = net(z1_req)
                u2 = net(z2_b)
                g1 = grad(u1.sum(), z1_req, create_graph=True)[0]
                du_dn_norm = torch.sum(g1 * dz1_b, dim=1, keepdim=True) / y_sd
                f1 = du_dn_norm - net.dynamical_F(torch.cat([z1_req, (u1 - y_mu) / y_sd, g1 / y_sd], dim=1))

                loss = (
                    0.5 * F.mse_loss(u1, y1_b) / (y_sd ** 2)
                    + 0.5 * F.mse_loss(u2, y2_b) / (y_sd ** 2)
                    + 0.05 * torch.mean(f1 ** 2)
                    + 0.04 * torch.mean(F.relu(((u2 - u1) / y_sd) * torch.sign(y1_b - y2_b - 0.1)))
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        return net, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        scores = []
        if len(groups) >= 2:
            for kf, hold_idx in enumerate(groups):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                snet, smu, ssd = self._fit_net(tr_sub, epochs_override=self.epochs, seed_offset=200 + kf)
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], smu, ssd)
                    with torch.no_grad():
                        yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            snet, smu, ssd = self._fit_net(
                [{"X": c0["X"][:nh], "y": c0["y"][:nh]}],
                epochs_override=self.epochs,
                seed_offset=201,
            )
            Zc = transform_features(c0["X"][nh:], smu, ssd)
            with torch.no_grad():
                yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
            scores = np.abs(c0["y"][nh:] - yh)

        fnet, fmu, fsd = self._fit_net(source_cells, epochs_override=self.epochs, seed_offset=0)

        def _pred_fn(X_in: np.ndarray) -> np.ndarray:
            Zt = transform_features(X_in, fmu, fsd)
            with torch.no_grad():
                return np.clip(fnet(torch.tensor(Zt, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0).astype(np.float32)

        outputs = []
        for tc in test_cells_list:
            y_pred = _pred_fn(tc["X"])
            tvr_pct = compute_tvr_collocation(_pred_fn, tc["X"], fmu, fsd)
            tvr_phys_pct = compute_tvr_physical(_pred_fn, tc["X"], fmu, fsd)
            iv = _finite_sample_cp_intervals(y_pred, scores, confidence_levels)
            outputs.append({"y_pred": y_pred, "intervals": iv, "tvr_pct": tvr_pct, "tvr_phys_pct": tvr_phys_pct})
        return outputs


# ==============================================================================
# BASELINE 3: Causal-Window BiLSTM (Properly Trained Minibatch AdamW)
# ==============================================================================
def _build_causal_windows(X: np.ndarray, y: np.ndarray, window: int = 8):
    N, D = X.shape
    Xw = np.zeros((N, window, D), dtype=np.float32)
    for i in range(N):
        start = max(0, i - window + 1)
        seg = X[start : i + 1]
        if len(seg) < window:
            pad = np.repeat(X[0:1], window - len(seg), axis=0)
            seg = np.concatenate([pad, seg], axis=0)
        Xw[i] = seg
    return Xw, y


class BiLSTMNet(nn.Module):
    def __init__(self, input_dim: int, y_mu: float, y_sd: float, hidden_dim: int = 24):
        super().__init__()
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        return self.y_mu + self.y_sd * self.head(out[:, -1, :])


class BiLSTMTrainer:
    def __init__(self, window: int = 8, epochs: int = 60, batch_size: int = 128, lr: float = 3.0e-3, seed: int = 42):
        self.window = window
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _fit_net(
        self,
        train_cells: list[dict],
        epochs_override: int | None = None,
        seed_offset: int = 0,
    ):
        set_deterministic_seed(self.seed + seed_offset)
        X_all = np.concatenate([c["X"] for c in train_cells], axis=0)
        y_all_raw = np.concatenate([c["y"] for c in train_cells], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        y_mu, y_sd = float(np.mean(y_all_raw)), float(max(np.std(y_all_raw), 1.5))

        Xw_l, Y_l = [], []
        for c in train_cells:
            Z = transform_features(c["X"], mu, sd)
            Xw, y = _build_causal_windows(Z, c["y"].astype(np.float32).reshape(-1, 1), window=self.window)
            Xw_l.append(Xw)
            Y_l.append(y)

        Xt = torch.tensor(np.concatenate(Xw_l, axis=0), dtype=torch.float32)
        Yt = torch.tensor(np.concatenate(Y_l, axis=0), dtype=torch.float32)

        net = BiLSTMNet(input_dim=X_all.shape[1], y_mu=y_mu, y_sd=y_sd, hidden_dim=24)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-3)
        n_ep = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1), eta_min=2e-4)
        B = len(Xt)
        bs = min(self.batch_size, B)

        for _ in range(n_ep):
            net.train()
            perm = torch.randperm(B)
            for start in range(0, B, bs):
                idx = perm[start : start + bs]
                loss = F.mse_loss(net(Xt[idx]), Yt[idx]) / (y_sd ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        return net, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        scores = []
        if len(groups) >= 2:
            for kf, hold_idx in enumerate(groups):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                snet, smu, ssd = self._fit_net(tr_sub, epochs_override=self.epochs, seed_offset=300 + kf)
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], smu, ssd)
                    Xwc, _ = _build_causal_windows(Zc, c_cal["y"], window=self.window)
                    with torch.no_grad():
                        yh = snet(torch.tensor(Xwc, dtype=torch.float32)).squeeze(-1).numpy()
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            snet, smu, ssd = self._fit_net(
                [{"X": c0["X"][:nh], "y": c0["y"][:nh]}],
                epochs_override=self.epochs,
                seed_offset=301,
            )
            Zc = transform_features(c0["X"][nh:], smu, ssd)
            Xwc, _ = _build_causal_windows(Zc, c0["y"][nh:], window=self.window)
            with torch.no_grad():
                yh = snet(torch.tensor(Xwc, dtype=torch.float32)).squeeze(-1).numpy()
            scores = np.abs(c0["y"][nh:] - yh)

        fnet, fmu, fsd = self._fit_net(source_cells, epochs_override=self.epochs, seed_offset=0)

        def _compute_bilstm_tvr_last_step(X_test: np.ndarray, physical: bool = False, n_draws: int = 4, seed: int = 123) -> float:
            rng = np.random.RandomState(seed)
            Zt = transform_features(X_test, fmu, fsd)
            Xwt, _ = _build_causal_windows(Zt, np.zeros(len(Zt), dtype=np.float32), window=self.window)
            X_rep_raw = np.repeat(X_test, n_draws, axis=0).astype(np.float64)
            noise = rng.normal(0.0, 0.22, size=X_rep_raw.shape) * fsd
            noise[:, -1] = 0.0
            X_col = X_rep_raw + noise
            X_plus, X_minus = X_col.copy(), X_col.copy()
            if physical and X_test.shape[1] == 18:
                cc_idx, cv_idx = 5, 13
                delta_cc = 0.05 * float(fsd[0, cc_idx])
                X_plus[:, cc_idx] = np.clip(X_col[:, cc_idx] + delta_cc, 1e-4, None)
                X_minus[:, cc_idx] = np.clip(X_col[:, cc_idx] - delta_cc, 1e-4, None)
                cv_pos = np.clip(X_col[:, cv_idx], 0.0, None)
                X_plus[:, cv_idx] = cv_pos
                X_minus[:, cv_idx] = cv_pos
                X_plus[:, 0] = X_plus[:, cc_idx] / (X_plus[:, cc_idx] + cv_pos + 1e-6)
                X_minus[:, 0] = X_minus[:, cc_idx] / (X_minus[:, cc_idx] + cv_pos + 1e-6)
            else:
                delta = 0.05 * float(fsd[0, 0])
                X_plus[:, 0] += delta
                X_minus[:, 0] -= delta
            Z_plus = transform_features(X_plus, fmu, fsd)
            Z_minus = transform_features(X_minus, fmu, fsd)
            Xw_rep = np.repeat(Xwt, n_draws, axis=0).astype(np.float32)
            Xw_plus = Xw_rep.copy()
            Xw_minus = Xw_rep.copy()
            Xw_plus[:, -1, :] = Z_plus
            Xw_minus[:, -1, :] = Z_minus
            with torch.no_grad():
                y_p = np.clip(fnet(torch.tensor(Xw_plus, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0)
                y_m = np.clip(fnet(torch.tensor(Xw_minus, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0)
            return float(np.mean((y_p - y_m) < -1e-5) * 100.0)

        outputs = []
        for tc in test_cells_list:
            Zt = transform_features(tc["X"], fmu, fsd)
            Xwt, _ = _build_causal_windows(Zt, tc["y"], window=self.window)
            with torch.no_grad():
                y_pred = np.clip(fnet(torch.tensor(Xwt, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0).astype(np.float32)
            tvr_pct = _compute_bilstm_tvr_last_step(tc["X"], physical=False)
            tvr_phys_pct = _compute_bilstm_tvr_last_step(tc["X"], physical=True)
            iv = _finite_sample_cp_intervals(y_pred, scores, confidence_levels)
            outputs.append({"y_pred": y_pred, "intervals": iv, "tvr_pct": tvr_pct, "tvr_phys_pct": tvr_phys_pct})
        return outputs


# ==============================================================================
# BASELINE 4: Gaussian Process Regression (Both Gaussian CI & Split-Conformal CI)
# ==============================================================================
class GPRTrainer:
    def __init__(self, max_train_samples: int = 600, max_cal_samples: int = 400, seed: int = 42):
        self.max_train_samples = max_train_samples
        self.max_cal_samples = max_cal_samples
        self.seed = seed

    def _fit_gpr(self, cells_list: list[dict], max_n: int):
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        Z_tr = transform_features(X_all, mu, sd)
        if len(Z_tr) > max_n:
            idx = np.linspace(0, len(Z_tr) - 1, max_n, dtype=int)
            Z_tr = Z_tr[idx]
            y_all = y_all[idx]
        kernel = (
            ConstantKernel(1.0, (1e-4, 1e4)) * RBF(length_scale=3.0, length_scale_bounds=(0.05, 500.0))
            + ConstantKernel(1.0, (1e-4, 1e4)) * Matern(length_scale=3.0, length_scale_bounds=(0.05, 500.0), nu=1.5)
            + WhiteKernel(noise_level=0.25, noise_level_bounds=(1e-5, 25.0))
        )
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=self.seed,
        )
        gpr.fit(Z_tr, y_all)
        return gpr, mu, sd

    def fit_and_predict_fold(
        self,
        source_cells: list[dict],
        test_cells_list: list[dict],
        confidence_levels=CONF_LEVELS,
        compute_split_cp: bool = True,
    ):
        cp_scores = None
        if compute_split_cp:
            M = len(source_cells)
            max_k = 3 if M <= 4 else 4
            groups = split_cells_groups(M, max_groups=max_k)
            scores = []
            if len(groups) >= 2:
                for hold_idx in groups:
                    tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                    cal_sub = [source_cells[i] for i in hold_idx]
                    mdl, smu, ssd = self._fit_gpr(tr_sub, self.max_cal_samples)
                    for c_cal in cal_sub:
                        yh = mdl.predict(transform_features(c_cal["X"], smu, ssd))
                        scores.append(np.abs(c_cal["y"] - yh))
                cp_scores = np.concatenate(scores, axis=0)
            else:
                c0 = source_cells[0]
                nh = int(0.75 * len(c0["X"]))
                mdl, smu, ssd = self._fit_gpr([{"X": c0["X"][:nh], "y": c0["y"][:nh]}], self.max_cal_samples)
                yh = mdl.predict(transform_features(c0["X"][nh:], smu, ssd))
                cp_scores = np.abs(c0["y"][nh:] - yh)

        gpr, mu, sd = self._fit_gpr(source_cells, self.max_train_samples)
        pred_fn = lambda X_in: gpr.predict(transform_features(X_in, mu, sd)).astype(np.float32)

        outputs = []
        for tc in test_cells_list:
            Z_te = transform_features(tc["X"], mu, sd)
            y_pred, y_std = gpr.predict(Z_te, return_std=True)
            y_pred = y_pred.astype(np.float32)
            y_std = np.maximum(y_std.astype(np.float32), 1e-3)
            tvr_pct = compute_tvr_collocation(pred_fn, tc["X"], mu, sd)
            tvr_phys_pct = compute_tvr_physical(pred_fn, tc["X"], mu, sd)
            iv_gauss = {}
            for conf in confidence_levels:
                z_crit = float(stats.norm.ppf(0.5 + 0.5 * conf))
                iv_gauss[conf] = (y_pred - z_crit * y_std, y_pred + z_crit * y_std)
            iv_cp = _finite_sample_cp_intervals(y_pred, cp_scores, confidence_levels) if cp_scores is not None else iv_gauss
            outputs.append({
                "y_pred": y_pred,
                "intervals": iv_gauss,
                "intervals_cp": iv_cp,
                "tvr_pct": tvr_pct,
                "tvr_phys_pct": tvr_phys_pct,
            })
        return outputs


# ==============================================================================
# BASELINE 5: Radial-Basis SVR (Both Homo. Split-CP & Adaptive Split-CP)
# ==============================================================================
class SVRTrainer:
    def __init__(self, C: float = 5.0, epsilon: float = 0.20):
        self.C = C
        self.epsilon = epsilon

    def _fit_svr(self, cells_list: list[dict]):
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        svr = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma="scale")
        svr.fit(transform_features(X_all, mu, sd), y_all)
        return svr, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        max_k = 3 if M <= 4 else 4
        groups = split_cells_groups(M, max_groups=max_k)
        homo_parts, sig_parts = [], []
        sub_refs = []
        if len(groups) >= 2:
            for hold_idx in groups:
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                mdl, smu, ssd = self._fit_svr(tr_sub)
                X_tr_sub = np.concatenate([c["X"] for c in tr_sub], axis=0)
                Z_tr_sub = transform_features(X_tr_sub, smu, ssd)
                Z_ref_sub = (
                    Z_tr_sub[np.linspace(0, len(Z_tr_sub) - 1, 160, dtype=int)]
                    if len(Z_tr_sub) > 160
                    else Z_tr_sub
                )
                sub_refs.append((smu, ssd, Z_ref_sub))
                for c_cal in cal_sub:
                    yh = mdl.predict(transform_features(c_cal["X"], smu, ssd)).astype(np.float32)
                    homo_parts.append(np.abs(c_cal["y"] - yh))
                    sig_parts.append(_compute_nonparam_scale(c_cal["X"], yh, smu, ssd, Z_ref_sub))
            homo_scores = np.concatenate(homo_parts, axis=0)
            sigma_cal = np.concatenate(sig_parts, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            mdl, smu, ssd = self._fit_svr([{"X": c0["X"][:nh], "y": c0["y"][:nh]}])
            Z_ref_sub = transform_features(c0["X"][:nh], smu, ssd)
            sub_refs.append((smu, ssd, Z_ref_sub))
            yh = mdl.predict(transform_features(c0["X"][nh:], smu, ssd)).astype(np.float32)
            homo_scores = np.abs(c0["y"][nh:] - yh)
            sigma_cal = _compute_nonparam_scale(c0["X"][nh:], yh, smu, ssd, Z_ref_sub)

        sig_floor = max(1e-2, 0.80 * float(np.median(sigma_cal)))
        adap_scores = homo_scores / np.maximum(sigma_cal, sig_floor)

        fmdl, fmu, fsd = self._fit_svr(source_cells)
        pred_fn = lambda X_in: fmdl.predict(transform_features(X_in, fmu, fsd)).astype(np.float32)

        outputs = []
        for tc in test_cells_list:
            y_pred = pred_fn(tc["X"])
            tvr_pct = compute_tvr_collocation(pred_fn, tc["X"], fmu, fsd)
            tvr_phys_pct = compute_tvr_physical(pred_fn, tc["X"], fmu, fsd)
            iv_homo = _finite_sample_cp_intervals(y_pred, homo_scores, confidence_levels)
            test_sigs = [
                _compute_nonparam_scale(tc["X"], y_pred, smu, ssd, zref)
                for smu, ssd, zref in sub_refs
            ]
            sigma_test = np.maximum(np.mean(np.stack(test_sigs, axis=0), axis=0), sig_floor).astype(np.float32)
            iv_adap = _finite_sample_cp_intervals(y_pred, adap_scores, confidence_levels, test_scale=sigma_test)
            outputs.append({
                "y_pred": y_pred,
                "intervals": iv_homo,
                "intervals_adaptive": iv_adap,
                "tvr_pct": tvr_pct,
                "tvr_phys_pct": tvr_phys_pct,
            })
        return outputs
