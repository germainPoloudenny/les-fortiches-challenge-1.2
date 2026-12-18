from __future__ import annotations
import math
import numpy as np
from .model import BPFAState
from .backend import Backend

_EPS = 1e-7

class BPFASampler:
    """
    Finite Beta-Bernoulli approximation to BPFA.

    Model
    -----
    y_i = M_i ⊙ [D (z_i ⊙ s_i)] + epsilon
    z_ik ~ Bernoulli(pi_k)
    pi_k ~ Beta(a/K, b(K-1)/K)
    s_ik ~ N(0, alpha_s^-1)
    d_k  ~ N(0, alpha_d^-1 I)
    epsilon ~ N(0, tau^-1 I)

    Notes
    -----
    * Global dictionary learning uses stochastic mini-batch Gibbs sweeps.
      This is an engineering approximation that makes K=512 practical.
    * Test-time code inference can hold D fixed, giving posterior samples
      of the missing-pixel reconstruction conditional on the learned D.
    """

    def __init__(
        self,
        k_max=512,
        alpha_s=1.0,
        alpha_d=1.0,
        beta_a=1.0,
        beta_b=1.0,
        noise_gamma_shape=1e-6,
        noise_gamma_rate=1e-6,
        backend="numpy",
        dtype="float32",
        seed=42,
    ):
        self.k_max = int(k_max)
        self.alpha_s = float(alpha_s)
        self.alpha_d = float(alpha_d)
        self.beta_a = float(beta_a)
        self.beta_b = float(beta_b)
        self.noise_gamma_shape = float(noise_gamma_shape)
        self.noise_gamma_rate = float(noise_gamma_rate)
        self.backend = Backend(backend, dtype)
        self.xp = self.backend.xp
        self.backend.seed(seed)
        self.state = None

    def _sigmoid(self, x):
        xp = self.xp
        x = xp.clip(x, -40.0, 40.0)
        return 1.0 / (1.0 + xp.exp(-x))

    def _init_state(self, patch_dim):
        xp = self.xp
        # d_k prior scale chosen so the initial reconstruction remains stable.
        D = xp.random.normal(
            0.0, 1.0 / math.sqrt(max(patch_dim, 1)),
            size=(patch_dim, self.k_max)
        ).astype(self.backend.dtype)

        a0 = self.beta_a / self.k_max
        b0 = self.beta_b * (self.k_max - 1.0) / self.k_max
        pi = xp.random.beta(a0, max(b0, _EPS), size=self.k_max).astype(self.backend.dtype)
        pi = xp.clip(pi, 1e-4, 1.0 - 1e-4)
        tau = self.backend.dtype(100.0)
        return D, pi, tau

    def _initialize_codes(self, n, pi):
        xp = self.xp
        Z = xp.random.random((n, self.k_max)) < pi[None, :]
        S = xp.random.normal(0.0, 1.0 / math.sqrt(self.alpha_s), size=(n, self.k_max))
        A = (Z * S).astype(self.backend.dtype)
        return Z, A

    def _sample_codes_sweep(self, Y, M, D, pi, tau, Z, A, R):
        """
        One Gibbs sweep over feature indicators and amplitudes.
        The amplitude is analytically integrated when sampling z_ik.
        """
        xp = self.xp
        n = Y.shape[0]

        for k in range(self.k_max):
            old_a = A[:, k].copy()
            dk = D[:, k]

            # Residual excluding atom k.
            R += old_a[:, None] * dk[None, :]

            obs_d2 = xp.sum(M * (dk[None, :] ** 2), axis=1)
            obs_dr = xp.sum(M * R * dk[None, :], axis=1)

            precision = self.alpha_s + tau * obs_d2
            mean = tau * obs_dr / xp.maximum(precision, _EPS)

            # Marginal likelihood ratio p(r|z=1) / p(r|z=0),
            # integrating out the Gaussian coefficient s.
            log_bf = (
                0.5 * (math.log(self.alpha_s) - xp.log(xp.maximum(precision, _EPS)))
                + 0.5 * ((tau * obs_dr) ** 2) / xp.maximum(precision, _EPS)
            )
            log_prior_odds = xp.log(pi[k] + _EPS) - xp.log(1.0 - pi[k] + _EPS)
            prob = self._sigmoid(log_prior_odds + log_bf)

            z_new = xp.random.random(n) < prob
            s_new = mean + xp.random.normal(size=n) / xp.sqrt(xp.maximum(precision, _EPS))
            a_new = z_new * s_new

            Z[:, k] = z_new
            A[:, k] = a_new
            R -= a_new[:, None] * dk[None, :]

        return Z, A, R

    def _sample_dictionary_sweep(self, Y, M, D, A, tau, R):
        xp = self.xp

        for k in range(self.k_max):
            ak = A[:, k].copy()
            old_d = D[:, k].copy()

            # Residual excluding atom k.
            R += ak[:, None] * old_d[None, :]

            a2 = ak[:, None] ** 2
            precision = self.alpha_d + tau * xp.sum(M * a2, axis=0)
            mean = (
                tau * xp.sum(M * R * ak[:, None], axis=0)
                / xp.maximum(precision, _EPS)
            )
            d_new = mean + xp.random.normal(size=D.shape[0]) / xp.sqrt(
                xp.maximum(precision, _EPS)
            )
            D[:, k] = d_new.astype(self.backend.dtype)

            R -= ak[:, None] * D[:, k][None, :]

        return D, R


    def _update_dictionary_block_complete(self, Y, D, A, tau):
        """
        Fast Gaussian-prior block MAP update for COMPLETE training patches.

        For global dictionary pre-training only:
            D = argmin_D tau/2 ||Y - A D^T||_F^2 + alpha_d/2 ||D||_F^2

        This avoids K sequential GPU kernel chains during global pre-training.
        Missing-data/local adaptation still uses the Gibbs atom-wise update.
        """
        xp = self.xp
        k = A.shape[1]
        gram = tau * (A.T @ A) + self.alpha_d * xp.eye(k, dtype=A.dtype)
        rhs = tau * (Y.T @ A)                  # [P, K]
        # Solve gram * D.T = rhs.T
        D_new = xp.linalg.solve(gram, rhs.T).T
        return D_new.astype(self.backend.dtype)

    def _sample_pi(self, Z):
        xp = self.xp
        n = Z.shape[0]
        a0 = self.beta_a / self.k_max
        b0 = self.beta_b * (self.k_max - 1.0) / self.k_max
        counts = xp.sum(Z, axis=0)
        pi = xp.random.beta(a0 + counts, b0 + n - counts)
        return xp.clip(pi, 1e-5, 1.0 - 1e-5).astype(self.backend.dtype)

    def _sample_noise_precision(self, R, M):
        xp = self.xp
        n_obs = xp.sum(M)
        sse = xp.sum((R * M) ** 2)
        shape = self.noise_gamma_shape + 0.5 * n_obs
        rate = self.noise_gamma_rate + 0.5 * sse
        # NumPy/CuPy gamma uses scale = 1/rate.
        draw = xp.random.gamma(shape, 1.0 / xp.maximum(rate, _EPS))
        return xp.asarray(draw, dtype=self.backend.dtype)

    def fit_global(
        self,
        patches,
        masks=None,
        iterations=250,
        batch_size=256,
        progress_callback=None,
    ):
        """
        Learn a global BPFA dictionary from training patches.

        The stochastic batch update is deliberate: a full Gibbs state over every
        patch from hundreds of 512x512 images is computationally unnecessary.
        """
        xp = self.xp
        Y_all = self.backend.asarray(patches)
        M_all = (
            xp.ones_like(Y_all, dtype=bool)
            if masks is None
            else xp.asarray(masks, dtype=bool)
        )

        n_all, p = Y_all.shape
        D, pi, tau = self._init_state(p)

        batch_size = min(int(batch_size), n_all)
        history = []

        for it in range(int(iterations)):
            idx = xp.random.choice(n_all, size=batch_size, replace=False)
            Y = Y_all[idx]
            M = M_all[idx]

            Z, A = self._initialize_codes(batch_size, pi)
            R = (Y - A @ D.T) * M

            # Two code sweeps per global stochastic update stabilize the local state.
            Z, A, R = self._sample_codes_sweep(Y, M, D, pi, tau, Z, A, R)
            Z, A, R = self._sample_codes_sweep(Y, M, D, pi, tau, Z, A, R)
            if bool(self.backend.to_numpy(xp.all(M))):
                D = self._update_dictionary_block_complete(Y, D, A, tau)
                R = (Y - A @ D.T) * M
            else:
                D, R = self._sample_dictionary_sweep(Y, M, D, A, tau, R)
            pi = self._sample_pi(Z)
            tau = self._sample_noise_precision(R, M)

            if (it + 1) % 5 == 0 or it == 0:
                active = int(self.backend.to_numpy(xp.sum(pi > 1e-3)))
                tau_cpu = float(self.backend.to_numpy(tau))
                rmse = float(self.backend.to_numpy(
                    xp.sqrt(xp.sum((R * M) ** 2) / xp.maximum(xp.sum(M), 1))
                ))
                row = {
                    "iteration": it + 1,
                    "active_atoms": active,
                    "noise_precision": tau_cpu,
                    "batch_rmse": rmse,
                }
                history.append(row)
                if progress_callback:
                    progress_callback(row)

        self.backend.synchronize()
        self.state = BPFAState(
            dictionary=self.backend.to_numpy(D),
            atom_probability=self.backend.to_numpy(pi),
            noise_precision=float(self.backend.to_numpy(tau)),
            alpha_s=self.alpha_s,
            alpha_d=self.alpha_d,
            patch_size=int(round(math.sqrt(p))),
            k_max=self.k_max,
        )
        return self.state, history

    def set_state(self, state: BPFAState):
        self.state = state
        if state.k_max != self.k_max:
            self.k_max = state.k_max

    def infer_patches(
        self,
        patches,
        masks,
        iterations=120,
        burn_in=60,
        thin=5,
        max_samples=32,
        adapt_dictionary=False,
        adaptation_iterations=0,
        max_active_atoms=128,
        pi_threshold=1e-3,
    ):
        """
        Posterior sampling for a batch of masked patches.

        Returns signal samples with shape [S, N, P].
        Observed-pixel preservation is intentionally performed later, after
        overlapping-patch aggregation, so the experimental pixels remain exact.
        """
        if self.state is None:
            raise RuntimeError("Load or fit a BPFAState before inference.")

        xp = self.xp
        Y = self.backend.asarray(patches)
        M = xp.asarray(masks, dtype=bool)

        D_full = self.backend.asarray(self.state.dictionary)
        pi_full = self.backend.asarray(self.state.atom_probability)

        # BPFA is sparse: inference should not pay for all K_max atoms.
        active = xp.where(pi_full >= float(pi_threshold))[0]
        if active.size == 0:
            active = xp.argsort(pi_full)[-min(16, self.k_max):]
        if active.size > int(max_active_atoms):
            order = xp.argsort(pi_full[active])
            active = active[order[-int(max_active_atoms):]]

        D = D_full[:, active].copy()
        pi = pi_full[active].copy()
        tau = self.backend.dtype(self.state.noise_precision)

        original_k = self.k_max
        self.k_max = int(D.shape[1])

        n = Y.shape[0]
        Z, A = self._initialize_codes(n, pi)
        R = (Y - A @ D.T) * M

        samples = []
        n_iter = max(int(iterations), int(burn_in) + 1)

        for it in range(n_iter):
            Z, A, R = self._sample_codes_sweep(Y, M, D, pi, tau, Z, A, R)

            if adapt_dictionary and it < int(adaptation_iterations):
                D, R = self._sample_dictionary_sweep(Y, M, D, A, tau, R)

            # Keep the global pi as a prior but allow mild local adaptation.
            local_counts = xp.sum(Z, axis=0)
            a_local = 20.0 * pi + local_counts
            b_local = 20.0 * (1.0 - pi) + n - local_counts
            pi = xp.random.beta(a_local, b_local)
            pi = xp.clip(pi, 1e-5, 1.0 - 1e-5).astype(self.backend.dtype)

            tau = self._sample_noise_precision(R, M)

            if it >= burn_in and ((it - burn_in) % max(1, thin) == 0):
                signal = A @ D.T
                samples.append(self.backend.to_numpy(signal).astype(np.float32))
                if len(samples) >= max_samples:
                    break

        if not samples:
            samples = [self.backend.to_numpy(A @ D.T).astype(np.float32)]

        self.backend.synchronize()
        self.k_max = original_k
        return np.stack(samples, axis=0)
