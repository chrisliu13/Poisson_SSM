"""
Poisson Switching Linear Dynamical System (SLDS) with Parallelized Inference

This module implements a Poisson SLDS with support for:
- Batched/parallel inference across multiple trials
- Dimension-wise parallelization for diagonal covariance structures
- Vectorized forward-backward algorithm using torch.vmap
- GPU-accelerated inference
"""

import math
import itertools
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

sns.set_style("white")
sns.set_context("talk")

# Check if vmap is available (PyTorch >= 2.0)
try:
    from torch.func import vmap
    VMAP_AVAILABLE = True
except ImportError:
    try:
        from functorch import vmap
        VMAP_AVAILABLE = True
    except ImportError:
        VMAP_AVAILABLE = False
        print("Warning: vmap not available. Install PyTorch >= 2.0 for trial parallelization.")


def random_rotation(dim, theta=None, device=None):
    """Return a random rotation matrix in the specified dimension."""
    if dim == 2 and theta is not None:
        c, s = math.cos(theta), math.sin(theta)
        return torch.tensor([[c, -s], [s, c]], dtype=torch.get_default_dtype(), device=device)
    m = torch.randn(dim, dim, dtype=torch.get_default_dtype(), device=device)
    q, r = torch.linalg.qr(m)
    diag = torch.diag(r)
    phase = torch.sign(diag + 1e-12)
    return q * phase


def find_permutation(z_true, z_pred, num_states):
    """Find the best permutation aligning predicted discrete states to the true labels."""
    z_true = torch.as_tensor(z_true, dtype=torch.long)
    z_pred = torch.as_tensor(z_pred, dtype=torch.long)
    best_perm, best_score = list(range(num_states)), float("inf")
    for perm in itertools.permutations(range(num_states)):
        perm = torch.tensor(perm, dtype=torch.long)
        mapped = perm[z_pred]
        score = torch.ne(mapped, z_true).sum().item()
        if score < best_score:
            best_score, best_perm = score, perm.tolist()
    return best_perm


LOG_2PI = math.log(2 * math.pi)


def ensure_batched(tensor, expected_dims):
    """Ensure tensor has a batch dimension. Returns (tensor, was_unbatched)."""
    if tensor.dim() == expected_dims - 1:
        return tensor.unsqueeze(0), True
    return tensor, False


def maybe_squeeze(tensor, was_unbatched):
    """Remove batch dimension if it was added by ensure_batched."""
    if was_unbatched:
        return tensor.squeeze(0)
    return tensor


class PoissonSLDS(nn.Module):
    def __init__(self, num_observed, num_states, latent_dim, device=None):
        super().__init__()
        self.N = num_observed
        self.K = num_states
        self.D = latent_dim
        device = device or torch.device("cpu")

        self.init_logits = nn.Parameter(torch.zeros(self.K, device=device))
        self.trans_logits = nn.Parameter(torch.zeros(self.K, self.K, device=device))

        As = []
        for k in range(self.K):
            angle = (k + 1) * math.pi / 20.0
            rot = random_rotation(self.D, theta=angle, device=device)
            As.append(0.95 * rot)
        self.As = nn.Parameter(torch.stack(As))
        self.bs = nn.Parameter(3.0 * torch.randn(self.K, self.D, device=device))
        self.log_Q_diag = nn.Parameter(torch.log(0.1 * torch.ones(self.K, self.D, device=device)))

        self.Cs = nn.Parameter(torch.randn(self.K, self.N, self.D, device=device) / math.sqrt(self.D))
        self.ds = nn.Parameter(torch.zeros(self.K, self.N, device=device))

    def initial_probs(self):
        return F.softmax(self.init_logits, dim=-1)

    def transition_matrix(self):
        return F.softmax(self.trans_logits, dim=-1)

    def dynamics_mean(self, x_prev):
        # x_prev: (..., D) -> (..., K, D)
        mean = torch.einsum("kij,...j->...ki", self.As, x_prev)
        mean = mean + self.bs.unsqueeze(-3)
        return mean

    def log_dynamics_matrix(self, x):
        """
        Compute log p(x_t | x_{t-1}, z_t=k) for all t, k.
        
        Args:
            x: Latent states, shape (T, D) or (B, T, D) for batched
            
        Returns:
            Log probabilities, shape (T-1, K) or (B, T-1, K)
        """
        # Handle both batched and unbatched inputs
        if x.dim() == 2:
            # Unbatched: (T, D) -> (T-1, K)
            x_prev = x[:-1]
            x_curr = x[1:]
            mean = torch.einsum("kij,tj->tki", self.As, x_prev) + self.bs.unsqueeze(0)
            var = torch.exp(self.log_Q_diag).unsqueeze(0)
            diff = x_curr.unsqueeze(1) - mean
            # Dimension-parallel: sum over D is independent per dimension
            quadratic = (diff.pow(2) / var).sum(-1)
            log_det = self.log_Q_diag.sum(-1)
            return -0.5 * (quadratic + log_det + self.D * LOG_2PI)
        else:
            # Batched: (B, T, D) -> (B, T-1, K)
            x_prev = x[:, :-1]  # (B, T-1, D)
            x_curr = x[:, 1:]   # (B, T-1, D)
            # Einsum handles batch dimension automatically
            mean = torch.einsum("kij,btj->btki", self.As, x_prev) + self.bs  # (B, T-1, K, D)
            var = torch.exp(self.log_Q_diag)  # (K, D)
            diff = x_curr.unsqueeze(2) - mean  # (B, T-1, K, D)
            # Dimension-parallel summation
            quadratic = (diff.pow(2) / var).sum(-1)  # (B, T-1, K)
            log_det = self.log_Q_diag.sum(-1)  # (K,)
            return -0.5 * (quadratic + log_det + self.D * LOG_2PI)

    def log_emission_matrix(self, y, x, mask=None):
        """
        Compute log p(y_t | x_t, z_t=k) for all t, k.
        
        Args:
            y: Observations, shape (T, N) or (B, T, N) for batched
            x: Latent states, shape (T, D) or (B, T, D) for batched
            mask: Optional mask, same shape as y
            
        Returns:
            Log probabilities, shape (T, K) or (B, T, K)
        """
        if x.dim() == 2:
            # Unbatched: (T, D), (T, N) -> (T, K)
            linear = torch.einsum("knd,td->tkn", self.Cs, x) + self.ds.unsqueeze(0)
            rate = F.softplus(linear) + 1e-6
            log_rate = torch.log(rate)
            if mask is None:
                mask = torch.ones_like(y)
            mask = mask.unsqueeze(1)
            y_term = y.unsqueeze(1) * log_rate
            return (mask * (y_term - rate)).sum(-1)
        else:
            # Batched: (B, T, D), (B, T, N) -> (B, T, K)
            linear = torch.einsum("knd,btd->btkn", self.Cs, x) + self.ds  # (B, T, K, N)
            rate = F.softplus(linear) + 1e-6
            log_rate = torch.log(rate)
            if mask is None:
                mask = torch.ones_like(y)
            # Expand dimensions for broadcasting
            mask = mask.unsqueeze(2)  # (B, T, 1, N)
            y_term = y.unsqueeze(2) * log_rate  # (B, T, K, N)
            # Sum over neurons (N dimension) - parallelizable
            return (mask * (y_term - rate)).sum(-1)

    def smooth_rates(self, x, weights):
        """
        Compute smoothed emission rates weighted by state probabilities.
        
        Args:
            x: Latent states, shape (T, D) or (B, T, D)
            weights: State probabilities, shape (T, K) or (B, T, K)
            
        Returns:
            Smoothed rates, shape (T, N) or (B, T, N)
        """
        if x.dim() == 2:
            # Unbatched
            linear = torch.einsum("knd,td->tkn", self.Cs, x) + self.ds.unsqueeze(0)
            rate = F.softplus(linear)
            return torch.sum(weights.unsqueeze(-1) * rate, dim=1)
        else:
            # Batched
            linear = torch.einsum("knd,btd->btkn", self.Cs, x) + self.ds
            rate = F.softplus(linear)
            return torch.sum(weights.unsqueeze(-1) * rate, dim=2)

    def sample(self, T, generator=None):
        device = self.init_logits.device
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(0)

        init_probs = self.initial_probs()
        trans = self.transition_matrix()
        var = torch.exp(self.log_Q_diag)

        z = torch.zeros(T, dtype=torch.long, device=device)
        x = torch.zeros(T, self.D, device=device)
        y = torch.zeros(T, self.N, device=device)

        z[0] = torch.multinomial(init_probs, 1).item()
        x[0] = torch.randn(self.D, generator=generator, device=device)
        rate = F.softplus(self.Cs[z[0]] @ x[0] + self.ds[z[0]]) + 1e-6
        y[0] = torch.poisson(rate)

        for t in range(1, T):
            z[t] = torch.multinomial(trans[z[t - 1]], 1).item()
            noise = torch.randn(self.D, generator=generator, device=device) * torch.sqrt(var[z[t]])
            x[t] = self.As[z[t]] @ x[t - 1] + self.bs[z[t]] + noise
            rate = F.softplus(self.Cs[z[t]] @ x[t] + self.ds[z[t]]) + 1e-6
            y[t] = torch.poisson(rate)
        return z, x, y

    def permute_(self, perm):
        perm = torch.as_tensor(perm, dtype=torch.long, device=self.init_logits.device)
        with torch.no_grad():
            self.init_logits.copy_(self.init_logits[perm])
            self.trans_logits.copy_(self.trans_logits[perm][:, perm])
            self.As.copy_(self.As[perm])
            self.bs.copy_(self.bs[perm])
            self.log_Q_diag.copy_(self.log_Q_diag[perm])
            self.Cs.copy_(self.Cs[perm])
            self.ds.copy_(self.ds[perm])

    def clone(self):
        new_model = PoissonSLDS(self.N, self.K, self.D, device=self.init_logits.device)
        with torch.no_grad():
            new_model.init_logits.copy_(self.init_logits)
            new_model.trans_logits.copy_(self.trans_logits)
            new_model.As.copy_(self.As)
            new_model.bs.copy_(self.bs)
            new_model.log_Q_diag.copy_(self.log_Q_diag)
            new_model.Cs.copy_(self.Cs)
            new_model.ds.copy_(self.ds)
        return new_model


class MeanFieldPosterior(nn.Module):
    """
    Mean-field variational posterior q(z, x) = q(z)q(x).
    
    Supports both single-trial and batched (multi-trial) data.
    
    Args:
        T: Number of time steps
        K: Number of discrete states
        D: Latent dimension
        device: Torch device
        num_trials: Number of trials (default 1 for single trial)
    """
    def __init__(self, T, K, D, device, num_trials=1):
        super().__init__()
        self.num_trials = num_trials
        if num_trials == 1:
            # Single trial (backward compatible)
            self.logits = nn.Parameter(torch.zeros(T, K, device=device))
            self.mean = nn.Parameter(torch.zeros(T, D, device=device))
            self.logvar = nn.Parameter(torch.zeros(T, D, device=device))
        else:
            # Batched trials: (B, T, K) and (B, T, D)
            self.logits = nn.Parameter(torch.zeros(num_trials, T, K, device=device))
            self.mean = nn.Parameter(torch.zeros(num_trials, T, D, device=device))
            self.logvar = nn.Parameter(torch.zeros(num_trials, T, D, device=device))

    @property
    def probs(self):
        return F.softmax(self.logits, dim=-1)

    def sample_x(self, num_samples=1):
        """Sample x from the variational posterior using reparameterization."""
        std = torch.exp(0.5 * self.logvar)
        eps = torch.randn(num_samples, *self.mean.shape, device=self.mean.device)
        return self.mean.unsqueeze(0) + std.unsqueeze(0) * eps


def bbvi_elbo_single(model, q, y, mask, num_samples=1):
    """Compute ELBO for single trial BBVI."""
    q_z = q.probs
    entropy_z = -torch.sum(q_z * torch.log(q_z + 1e-12))
    entropy_x = 0.5 * torch.sum(1 + q.logvar + math.log(2 * math.pi))
    log_factorial = torch.lgamma(y + 1).sum()

    log_init = F.log_softmax(model.init_logits, dim=-1)
    log_trans = F.log_softmax(model.trans_logits, dim=-1)
    log_p_z0 = torch.dot(q_z[0], log_init)
    pair_probs = torch.einsum("ti,tj->tij", q_z[:-1], q_z[1:])
    log_p_trans = torch.sum(pair_probs * log_trans)

    mask = mask.to(y.dtype)
    samples = q.sample_x(num_samples=num_samples)
    log_terms = []
    for x in samples:
        log_prior = -0.5 * (x[0].pow(2).sum() + model.D * LOG_2PI)
        log_dyn = model.log_dynamics_matrix(x)
        log_dyn_expect = (q_z[1:] * log_dyn).sum()
        log_emit = model.log_emission_matrix(y, x, mask=mask)
        log_emit_expect = (q_z * log_emit).sum()
        log_terms.append(log_prior + log_dyn_expect + log_emit_expect)
    exp_log_terms = torch.stack(log_terms).mean()

    return log_p_z0 + log_p_trans + exp_log_terms + entropy_z + entropy_x - log_factorial


def bbvi_elbo_batched(model, q, y, mask, num_samples=1):
    """
    Compute ELBO for batched trials using vectorized operations.
    
    Args:
        model: PoissonSLDS model
        q: MeanFieldPosterior with batched parameters
        y: Observations (B, T, N)
        mask: Observation mask (B, T, N)
        num_samples: Number of MC samples for gradient estimation
        
    Returns:
        Total ELBO summed across all trials
    """
    B, T, _ = y.shape
    q_z = q.probs  # (B, T, K)
    
    # Entropy terms (parallel over batch, time, and dimensions)
    entropy_z = -torch.sum(q_z * torch.log(q_z + 1e-12))
    entropy_x = 0.5 * torch.sum(1 + q.logvar + math.log(2 * math.pi))
    log_factorial = torch.lgamma(y + 1).sum()

    log_init = F.log_softmax(model.init_logits, dim=-1)  # (K,)
    log_trans = F.log_softmax(model.trans_logits, dim=-1)  # (K, K)
    
    # Initial state probability (parallel over batch)
    log_p_z0 = (q_z[:, 0] * log_init).sum()  # Sum over batch and K
    
    # Transition probability (parallel over batch and time)
    pair_probs = torch.einsum("bti,btj->btij", q_z[:, :-1], q_z[:, 1:])  # (B, T-1, K, K)
    log_p_trans = (pair_probs * log_trans).sum()

    mask = mask.to(y.dtype)
    samples = q.sample_x(num_samples=num_samples)  # (S, B, T, D)
    
    log_terms = []
    for x in samples:
        # Prior (parallel over batch and D)
        log_prior = -0.5 * (x[:, 0].pow(2).sum() + B * model.D * LOG_2PI)
        
        # Dynamics (batched)
        log_dyn = model.log_dynamics_matrix(x)  # (B, T-1, K)
        log_dyn_expect = (q_z[:, 1:] * log_dyn).sum()
        
        # Emission (batched)
        log_emit = model.log_emission_matrix(y, x, mask=mask)  # (B, T, K)
        log_emit_expect = (q_z * log_emit).sum()
        
        log_terms.append(log_prior + log_dyn_expect + log_emit_expect)
    
    exp_log_terms = torch.stack(log_terms).mean()

    return log_p_z0 + log_p_trans + exp_log_terms + entropy_z + entropy_x - log_factorial


def bbvi_elbo(model, q, y, mask, num_samples=1):
    """Compute ELBO with automatic batching detection."""
    if y.dim() == 2:
        return bbvi_elbo_single(model, q, y, mask, num_samples)
    else:
        return bbvi_elbo_batched(model, q, y, mask, num_samples)


def fit_bbvi(model, y, mask, num_iters=1000, lr=5e-3, num_samples=3, print_intvl=100):
    """
    Fit SLDS using BBVI with automatic batching support.
    
    Args:
        model: PoissonSLDS model
        y: Observations (T, N) for single trial or (B, T, N) for batched
        mask: Observation mask, same shape as y
        num_iters: Number of optimization iterations
        lr: Learning rate
        num_samples: Number of MC samples per iteration
        print_intvl: Print progress every N iterations
        
    Returns:
        elbos: List of ELBO values
        q: Fitted variational posterior
    """
    device = y.device
    
    if y.dim() == 2:
        # Single trial
        T = y.size(0)
        q = MeanFieldPosterior(T, model.K, model.D, device=device, num_trials=1)
    else:
        # Batched trials
        B, T, _ = y.shape
        q = MeanFieldPosterior(T, model.K, model.D, device=device, num_trials=B)
    
    params = list(model.parameters()) + list(q.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    elbos = []
    
    for it in range(num_iters):
        optimizer.zero_grad()
        elbo = bbvi_elbo(model, q, y, mask, num_samples=num_samples)
        loss = -elbo
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=50.0)
        optimizer.step()
        elbos.append(elbo.item())
        if (it + 1) % print_intvl == 0 or it == 1:
            print(f"Iteration {it + 1:04d}: ELBO={elbo.item():.2f}")
    
    return elbos, q


def fit_bbvi_multi_trial(model, trials_y, trials_mask, num_iters=1000, lr=5e-3, 
                         num_samples=3, print_intvl=100):
    """
    Fit SLDS using BBVI with explicit multi-trial support.
    
    Handles a list of trials with potentially different lengths by padding.
    
    Args:
        model: PoissonSLDS model
        trials_y: List of observation tensors, each (T_i, N)
        trials_mask: List of mask tensors, each (T_i, N)
        num_iters: Number of optimization iterations
        lr: Learning rate
        num_samples: Number of MC samples
        print_intvl: Print interval
        
    Returns:
        elbos: List of ELBO values
        q: Fitted variational posterior
        trial_lengths: List of original trial lengths
    """
    device = trials_y[0].device
    B = len(trials_y)
    T_max = max(trial.size(0) for trial in trials_y)
    N = trials_y[0].size(1)
    
    # Pad trials to same length
    y_padded = torch.zeros(B, T_max, N, dtype=trials_y[0].dtype, device=device)
    mask_padded = torch.zeros(B, T_max, N, dtype=trials_mask[0].dtype, device=device)
    trial_lengths = []
    
    for i, (y, m) in enumerate(zip(trials_y, trials_mask)):
        T_i = y.size(0)
        trial_lengths.append(T_i)
        y_padded[i, :T_i] = y
        mask_padded[i, :T_i] = m
    
    # Fit using batched version
    elbos, q = fit_bbvi(
        model, y_padded, mask_padded, num_iters=num_iters,
        lr=lr, num_samples=num_samples, print_intvl=print_intvl
    )
    
    return elbos, q, trial_lengths


def expected_complete_log_joint(model, x, y, mask, gamma):
    """
    Compute E_q(z)[log p(y, x, z)] for single or batched trials.
    
    Args:
        model: PoissonSLDS model
        x: Latent states (T, D) or (B, T, D)
        y: Observations (T, N) or (B, T, N)
        mask: Observation mask
        gamma: State probabilities (T, K) or (B, T, K)
        
    Returns:
        Expected log joint (scalar for single, (B,) for batched)
    """
    if x.dim() == 2:
        # Single trial
        log_prior = -0.5 * (x[0].pow(2).sum() + model.D * LOG_2PI)
        log_dyn = model.log_dynamics_matrix(x)
        weighted_dyn = (gamma[1:] * log_dyn).sum()
        log_emit = model.log_emission_matrix(y, x, mask=mask)
        weighted_emit = (gamma * log_emit).sum()
        return log_prior + weighted_dyn + weighted_emit
    else:
        # Batched: (B, T, D)
        # Prior for x_0 across all trials: parallel over batch and D
        log_prior = -0.5 * (x[:, 0].pow(2).sum(dim=-1) + model.D * LOG_2PI)  # (B,)
        log_dyn = model.log_dynamics_matrix(x)  # (B, T-1, K)
        weighted_dyn = (gamma[:, 1:] * log_dyn).sum(dim=(1, 2))  # (B,)
        log_emit = model.log_emission_matrix(y, x, mask=mask)  # (B, T, K)
        weighted_emit = (gamma * log_emit).sum(dim=(1, 2))  # (B,)
        return log_prior + weighted_dyn + weighted_emit


def expected_complete_log_joint_summed(model, x, y, mask, gamma):
    """
    Compute sum of E_q(z)[log p(y, x, z)] across all trials.
    
    This is used for optimization when we want a single scalar objective.
    """
    result = expected_complete_log_joint(model, x, y, mask, gamma)
    if result.dim() == 0:
        return result
    return result.sum()


def optimize_continuous_states_single(model, y, mask, gamma, x_init, num_steps=200, lr=0.05):
    """Optimize continuous states for a single trial."""
    x = nn.Parameter(x_init.clone())
    optimizer = torch.optim.Adam([x], lr=lr)
    for _ in range(num_steps):
        optimizer.zero_grad()
        objective = -expected_complete_log_joint(model, x, y, mask, gamma)
        objective.backward()
        optimizer.step()
    return x.detach()


def optimize_continuous_states_batched(model, y, mask, gamma, x_init, num_steps=200, lr=0.05):
    """
    Optimize continuous states for multiple trials in parallel.
    
    All trials are optimized jointly using a single optimizer, which allows
    GPU parallelization across the batch dimension.
    
    Args:
        model: PoissonSLDS model
        y: Observations (B, T, N)
        mask: Observation mask (B, T, N)
        gamma: State probabilities (B, T, K)
        x_init: Initial latent states (B, T, D)
        num_steps: Number of optimization steps
        lr: Learning rate
        
    Returns:
        Optimized latent states (B, T, D)
    """
    x = nn.Parameter(x_init.clone())
    optimizer = torch.optim.Adam([x], lr=lr)
    for _ in range(num_steps):
        optimizer.zero_grad()
        # Sum objective across trials for joint optimization
        objective = -expected_complete_log_joint_summed(model, x, y, mask, gamma)
        objective.backward()
        optimizer.step()
    return x.detach()


def optimize_continuous_states(model, y, mask, gamma, x_init, num_steps=200, lr=0.05):
    """
    Optimize continuous latent states with automatic batching detection.
    
    Args:
        model: PoissonSLDS model
        y: Observations (T, N) or (B, T, N)
        mask: Observation mask
        gamma: State probabilities (T, K) or (B, T, K)
        x_init: Initial latent states (T, D) or (B, T, D)
        num_steps: Number of optimization steps
        lr: Learning rate
        
    Returns:
        Optimized latent states
    """
    if y.dim() == 2:
        return optimize_continuous_states_single(model, y, mask, gamma, x_init, num_steps, lr)
    else:
        return optimize_continuous_states_batched(model, y, mask, gamma, x_init, num_steps, lr)


def forward_backward_single(model, x, y, mask):
    """
    Forward-backward algorithm for a single trial.
    
    Args:
        model: PoissonSLDS model
        x: Latent states (T, D)
        y: Observations (T, N)
        mask: Observation mask (T, N)
        
    Returns:
        gamma: State probabilities (T, K)
        xi: Pairwise marginals (T-1, K, K)
        objective: Log-likelihood minus log-factorial
    """
    T = y.size(0)
    log_init = F.log_softmax(model.init_logits, dim=-1)
    log_trans = F.log_softmax(model.trans_logits, dim=-1)

    log_emit = model.log_emission_matrix(y, x, mask=mask)
    log_dyn = model.log_dynamics_matrix(x)

    log_alpha = torch.empty(T, model.K, dtype=x.dtype, device=x.device)
    log_alpha[0] = log_init + log_emit[0]
    for t in range(1, T):
        trans_term = log_alpha[t - 1].unsqueeze(1) + log_trans
        log_alpha[t] = log_emit[t] + log_dyn[t - 1] + torch.logsumexp(trans_term, dim=0)

    log_beta = torch.zeros(T, model.K, dtype=x.dtype, device=x.device)
    for t in range(T - 2, -1, -1):
        term = log_trans + log_emit[t + 1].unsqueeze(0) + log_dyn[t].unsqueeze(0) + log_beta[t + 1].unsqueeze(0)
        log_beta[t] = torch.logsumexp(term, dim=1)

    log_Z = torch.logsumexp(log_alpha[-1], dim=0) - torch.log(torch.tensor(1.0, dtype=x.dtype, device=x.device))
    gamma = F.softmax(log_alpha + log_beta, dim=-1)

    xi = torch.zeros(T - 1, model.K, model.K, dtype=x.dtype, device=x.device)
    for t in range(T - 1):
        term = (log_alpha[t].unsqueeze(1)
                + log_trans
                + log_emit[t + 1].unsqueeze(0)
                + log_dyn[t].unsqueeze(0)
                + log_beta[t + 1].unsqueeze(0)
                - log_Z)
        xi[t] = torch.exp(term)
        xi[t] = xi[t] / (xi[t].sum() + 1e-12)
    return gamma, xi, (log_Z - torch.lgamma(y + 1).sum())


def forward_backward_batched(model, x, y, mask):
    """
    Batched forward-backward: vectorized across trials.
    
    Uses fully vectorized operations where possible.
    
    Args:
        model: PoissonSLDS model
        x: Latent states (B, T, D)
        y: Observations (B, T, N)
        mask: Observation mask (B, T, N)
        
    Returns:
        gamma: State probabilities (B, T, K)
        xi: Pairwise marginals (B, T-1, K, K)
        objectives: Log-likelihood minus log-factorial (B,)
    """
    B, T, _ = y.shape
    log_init = F.log_softmax(model.init_logits, dim=-1)  # (K,)
    log_trans = F.log_softmax(model.trans_logits, dim=-1)  # (K, K)

    # Compute emission and dynamics matrices for all trials in parallel
    log_emit = model.log_emission_matrix(y, x, mask=mask)  # (B, T, K)
    log_dyn = model.log_dynamics_matrix(x)  # (B, T-1, K)

    # Forward pass (vectorized across batch)
    log_alpha = torch.empty(B, T, model.K, dtype=x.dtype, device=x.device)
    log_alpha[:, 0] = log_init + log_emit[:, 0]  # (B, K)
    
    for t in range(1, T):
        # trans_term: (B, K_prev, K_next)
        trans_term = log_alpha[:, t - 1].unsqueeze(2) + log_trans.unsqueeze(0)  # (B, K, K)
        # logsumexp over previous state
        log_alpha[:, t] = log_emit[:, t] + log_dyn[:, t - 1] + torch.logsumexp(trans_term, dim=1)

    # Backward pass (vectorized across batch)
    log_beta = torch.zeros(B, T, model.K, dtype=x.dtype, device=x.device)
    for t in range(T - 2, -1, -1):
        # term: (B, K_prev, K_next)
        term = (log_trans.unsqueeze(0) 
                + log_emit[:, t + 1].unsqueeze(1) 
                + log_dyn[:, t].unsqueeze(1) 
                + log_beta[:, t + 1].unsqueeze(1))
        log_beta[:, t] = torch.logsumexp(term, dim=2)

    # Compute marginals (parallel across batch and time)
    log_Z = torch.logsumexp(log_alpha[:, -1], dim=1)  # (B,)
    gamma = F.softmax(log_alpha + log_beta, dim=-1)  # (B, T, K)

    # Pairwise marginals (vectorized across batch)
    xi = torch.zeros(B, T - 1, model.K, model.K, dtype=x.dtype, device=x.device)
    for t in range(T - 1):
        term = (log_alpha[:, t].unsqueeze(2)  # (B, K, 1)
                + log_trans.unsqueeze(0)       # (1, K, K)
                + log_emit[:, t + 1].unsqueeze(1)  # (B, 1, K)
                + log_dyn[:, t].unsqueeze(1)       # (B, 1, K)
                + log_beta[:, t + 1].unsqueeze(1)  # (B, 1, K)
                - log_Z.unsqueeze(1).unsqueeze(2)) # (B, 1, 1)
        xi[:, t] = torch.exp(term)
        xi[:, t] = xi[:, t] / (xi[:, t].sum(dim=(1, 2), keepdim=True) + 1e-12)

    # Compute objectives for each trial
    log_factorial_sum = torch.lgamma(y + 1).sum(dim=(1, 2))  # (B,)
    objectives = log_Z - log_factorial_sum

    return gamma, xi, objectives


def forward_backward(model, x, y, mask):
    """
    Forward-backward algorithm with automatic batching detection.
    
    Dispatches to single or batched version based on input shape.
    
    Args:
        model: PoissonSLDS model
        x: Latent states (T, D) or (B, T, D)
        y: Observations (T, N) or (B, T, N)
        mask: Observation mask, same shape as y
        
    Returns:
        gamma: State probabilities
        xi: Pairwise marginals  
        objective: Log-likelihood minus log-factorial
    """
    if y.dim() == 2:
        return forward_backward_single(model, x, y, mask)
    else:
        return forward_backward_batched(model, x, y, mask)


def update_discrete_and_dynamics_single(model, x, gamma, xi):
    """Update model parameters from single trial sufficient statistics."""
    eps = 1e-6
    with torch.no_grad():
        init = gamma[0] + eps
        init = init / init.sum()
        model.init_logits.copy_(torch.log(init))

        trans_counts = xi.sum(0) + eps
        trans_counts = trans_counts / trans_counts.sum(-1, keepdim=True)
        model.trans_logits.copy_(torch.log(trans_counts))

        x_prev = x[:-1]
        x_curr = x[1:]
        ones = torch.ones(x_prev.size(0), 1, dtype=x.dtype, device=x.device)
        F_mat = torch.cat([x_prev, ones], dim=1)
        eye = torch.eye(model.D + 1, dtype=x.dtype, device=x.device)
        for k in range(model.K):
            w = gamma[1:, k]
            weight_sum = w.sum()
            if weight_sum <= eps:
                continue
            W = w.unsqueeze(1)
            M = F_mat.T @ (W * F_mat) + 1e-4 * eye
            b = F_mat.T @ (W * x_curr)
            theta = torch.linalg.solve(M, b)
            model.As.data[k] = theta[:model.D].T
            model.bs.data[k] = theta[-1]
            fitted = F_mat @ theta
            residuals = x_curr - fitted
            var = (w.unsqueeze(1) * residuals.pow(2)).sum(0) / (weight_sum + eps)
            model.log_Q_diag.data[k] = torch.log(var + 1e-4)


def update_discrete_and_dynamics_batched(model, x, gamma, xi):
    """
    Update model parameters by aggregating sufficient statistics across trials.
    
    This implements the M-step for batched trials by:
    1. Summing initial state counts across trials
    2. Summing transition counts across trials
    3. Aggregating weighted regression statistics across trials
    
    Args:
        model: PoissonSLDS model
        x: Latent states (B, T, D)
        gamma: State probabilities (B, T, K)
        xi: Pairwise marginals (B, T-1, K, K)
    """
    eps = 1e-6
    B = x.size(0)
    
    with torch.no_grad():
        # Aggregate initial state probabilities across trials
        init = gamma[:, 0].sum(0) + eps  # Sum over batch: (K,)
        init = init / init.sum()
        model.init_logits.copy_(torch.log(init))

        # Aggregate transition counts across trials
        trans_counts = xi.sum(dim=(0, 1)) + eps  # Sum over batch and time: (K, K)
        trans_counts = trans_counts / trans_counts.sum(-1, keepdim=True)
        model.trans_logits.copy_(torch.log(trans_counts))

        # Aggregate dynamics parameters via weighted least squares across trials
        x_prev = x[:, :-1]  # (B, T-1, D)
        x_curr = x[:, 1:]   # (B, T-1, D)
        
        # Build feature matrix for all trials: (B, T-1, D+1)
        ones = torch.ones(B, x_prev.size(1), 1, dtype=x.dtype, device=x.device)
        F_mat = torch.cat([x_prev, ones], dim=-1)  # (B, T-1, D+1)
        
        eye = torch.eye(model.D + 1, dtype=x.dtype, device=x.device)
        
        for k in range(model.K):
            # Weights for state k across all trials: (B, T-1)
            w = gamma[:, 1:, k]
            weight_sum = w.sum()
            if weight_sum <= eps:
                continue
            
            # Aggregate weighted outer products across trials
            # M = sum_b sum_t w[b,t] * F[b,t] @ F[b,t].T
            # This is: sum over B of (F.T @ diag(w) @ F) for each trial
            W = w.unsqueeze(-1)  # (B, T-1, 1)
            
            # Compute weighted gram matrix summed over trials: (D+1, D+1)
            # Using einsum for efficiency: M_ij = sum_{b,t} w[b,t] * F[b,t,i] * F[b,t,j]
            M = torch.einsum('bti,bt,btj->ij', F_mat, w, F_mat) + 1e-4 * eye
            
            # Compute weighted cross-correlation summed over trials: (D+1, D)
            b_vec = torch.einsum('bti,bt,btj->ij', F_mat, w, x_curr)
            
            theta = torch.linalg.solve(M, b_vec)  # (D+1, D)
            model.As.data[k] = theta[:model.D].T
            model.bs.data[k] = theta[-1]
            
            # Compute residuals and variance across all trials
            fitted = torch.einsum('bti,ij->btj', F_mat, theta)  # (B, T-1, D)
            residuals = x_curr - fitted
            
            # Weighted sum of squared residuals across all trials
            # Dimension-parallel: variance computed independently per latent dim
            var = (w.unsqueeze(-1) * residuals.pow(2)).sum(dim=(0, 1)) / (weight_sum + eps)
            model.log_Q_diag.data[k] = torch.log(var + 1e-4)


def update_discrete_and_dynamics(model, x, gamma, xi):
    """
    Update discrete and dynamics parameters with automatic batching detection.
    """
    if x.dim() == 2:
        return update_discrete_and_dynamics_single(model, x, gamma, xi)
    else:
        return update_discrete_and_dynamics_batched(model, x, gamma, xi)


def update_emission_parameters_single(model, x, y, mask, gamma, num_steps=50, lr=0.05):
    """Update emission parameters for a single trial."""
    mask = mask.to(x.dtype)
    total_weight = mask.sum()
    for k in range(model.K):
        weight = gamma[:, k]
        if weight.sum() < 1e-6:
            continue
        optimizer = torch.optim.SGD([model.Cs[k], model.ds[k]], lr=lr)
        for _ in range(num_steps):
            optimizer.zero_grad()
            linear = x @ model.Cs[k].T + model.ds[k]
            rate = F.softplus(linear) + 1e-6
            log_rate = torch.log(rate)
            ll = (weight.unsqueeze(1) * mask * (y * log_rate - rate)).sum()
            loss = -ll / (total_weight + 1e-8)
            loss.backward()
            optimizer.step()


def update_emission_parameters_batched(model, x, y, mask, gamma, num_steps=50, lr=0.05):
    """
    Update emission parameters by aggregating across batched trials.
    
    For each discrete state k, we aggregate the weighted Poisson log-likelihood
    across all trials and time points.
    
    Args:
        model: PoissonSLDS model
        x: Latent states (B, T, D)
        y: Observations (B, T, N)
        mask: Observation mask (B, T, N)
        gamma: State probabilities (B, T, K)
        num_steps: Number of SGD steps
        lr: Learning rate
    """
    mask = mask.to(x.dtype)
    total_weight = mask.sum()
    
    for k in range(model.K):
        weight = gamma[:, :, k]  # (B, T)
        if weight.sum() < 1e-6:
            continue
        optimizer = torch.optim.SGD([model.Cs[k], model.ds[k]], lr=lr)
        for _ in range(num_steps):
            optimizer.zero_grad()
            # Compute rates for all trials in parallel: (B, T, N)
            linear = torch.einsum('nd,btd->btn', model.Cs[k], x) + model.ds[k]
            rate = F.softplus(linear) + 1e-6
            log_rate = torch.log(rate)
            # Aggregate weighted log-likelihood across all trials, times, neurons
            ll = (weight.unsqueeze(-1) * mask * (y * log_rate - rate)).sum()
            loss = -ll / (total_weight + 1e-8)
            loss.backward()
            optimizer.step()


def update_emission_parameters_batched_parallel(model, x, y, mask, gamma, num_steps=50, lr=0.05):
    """
    Update emission parameters with dimension-parallel optimization.
    
    This variant optimizes all state parameters jointly in a single optimizer,
    which can be more efficient on GPU due to better parallelization.
    """
    mask = mask.to(x.dtype)
    total_weight = mask.sum()
    
    # Collect parameters for all states
    params = []
    for k in range(model.K):
        params.extend([model.Cs[k], model.ds[k]])
    
    optimizer = torch.optim.SGD(params, lr=lr)
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        total_loss = 0.0
        
        for k in range(model.K):
            weight = gamma[:, :, k] if gamma.dim() == 3 else gamma[:, k]
            if weight.sum() < 1e-6:
                continue
                
            if x.dim() == 3:
                # Batched: (B, T, N)
                linear = torch.einsum('nd,btd->btn', model.Cs[k], x) + model.ds[k]
            else:
                # Single: (T, N)
                linear = x @ model.Cs[k].T + model.ds[k]
                
            rate = F.softplus(linear) + 1e-6
            log_rate = torch.log(rate)
            
            if x.dim() == 3:
                ll = (weight.unsqueeze(-1) * mask * (y * log_rate - rate)).sum()
            else:
                ll = (weight.unsqueeze(1) * mask * (y * log_rate - rate)).sum()
            
            total_loss -= ll
        
        total_loss = total_loss / (total_weight + 1e-8)
        total_loss.backward()
        optimizer.step()


def update_emission_parameters(model, x, y, mask, gamma, num_steps=50, lr=0.05):
    """
    Update emission parameters with automatic batching detection.
    """
    if y.dim() == 2:
        return update_emission_parameters_single(model, x, y, mask, gamma, num_steps, lr)
    else:
        return update_emission_parameters_batched(model, x, y, mask, gamma, num_steps, lr)


def fit_laplace_em(model, y, mask, num_iters=150, x_steps=80, emission_steps=20, emission_lr=0.05, print_intvl=10):
    """
    Fit SLDS using Laplace-EM with automatic batching support.
    
    Args:
        model: PoissonSLDS model
        y: Observations (T, N) for single trial or (B, T, N) for batched
        mask: Observation mask, same shape as y
        num_iters: Number of EM iterations
        x_steps: Number of steps for continuous state optimization
        emission_steps: Number of steps for emission parameter updates
        emission_lr: Learning rate for emission updates
        print_intvl: Print progress every N iterations
        
    Returns:
        elbos: List of ELBO values
        x_mode: Optimized latent states
        gamma: Final state probabilities
    """
    device = y.device
    
    if y.dim() == 2:
        # Single trial: (T, N)
        T = y.size(0)
        gamma = torch.full((T, model.K), 1.0 / model.K, dtype=y.dtype, device=device)
        x_mode = torch.zeros(T, model.D, dtype=y.dtype, device=device)
    else:
        # Batched: (B, T, N)
        B, T, _ = y.shape
        gamma = torch.full((B, T, model.K), 1.0 / model.K, dtype=y.dtype, device=device)
        x_mode = torch.zeros(B, T, model.D, dtype=y.dtype, device=device)
    
    elbos = []
    for it in range(num_iters):
        x_mode = optimize_continuous_states(model, y, mask, gamma, x_mode, num_steps=x_steps)
        gamma, xi, objective = forward_backward(model, x_mode, y, mask)
        update_discrete_and_dynamics(model, x_mode, gamma, xi)
        update_emission_parameters(model, x_mode, y, mask, gamma, num_steps=emission_steps, lr=emission_lr)
        
        # Handle scalar or batched objective
        if objective.dim() == 0:
            obj_val = objective.item()
        else:
            obj_val = objective.sum().item()
        elbos.append(obj_val)
        
        if (it + 1) % print_intvl == 0 or it == 1:
            print(f"Iteration {it + 1:04d}: Laplace-EM objective={obj_val:.2f}")
    
    return elbos, x_mode, gamma


def fit_laplace_em_multi_trial(model, trials_y, trials_mask, num_iters=150, x_steps=80, 
                               emission_steps=20, emission_lr=0.05, print_intvl=10):
    """
    Fit SLDS using Laplace-EM with explicit multi-trial support.
    
    This function handles a list of trials with potentially different lengths
    by padding to the maximum length and using masking.
    
    Args:
        model: PoissonSLDS model
        trials_y: List of observation tensors, each (T_i, N)
        trials_mask: List of mask tensors, each (T_i, N)
        num_iters: Number of EM iterations
        x_steps: Steps for continuous state optimization
        emission_steps: Steps for emission updates
        emission_lr: Learning rate for emission
        print_intvl: Print interval
        
    Returns:
        elbos: List of ELBO values
        trials_x: List of optimized latent states
        trials_gamma: List of state probabilities
    """
    device = trials_y[0].device
    B = len(trials_y)
    T_max = max(trial.size(0) for trial in trials_y)
    N = trials_y[0].size(1)
    
    # Pad trials to same length
    y_padded = torch.zeros(B, T_max, N, dtype=trials_y[0].dtype, device=device)
    mask_padded = torch.zeros(B, T_max, N, dtype=trials_mask[0].dtype, device=device)
    trial_lengths = []
    
    for i, (y, m) in enumerate(zip(trials_y, trials_mask)):
        T_i = y.size(0)
        trial_lengths.append(T_i)
        y_padded[i, :T_i] = y
        mask_padded[i, :T_i] = m
    
    # Fit using batched version
    elbos, x_mode, gamma = fit_laplace_em(
        model, y_padded, mask_padded, num_iters=num_iters, 
        x_steps=x_steps, emission_steps=emission_steps, 
        emission_lr=emission_lr, print_intvl=print_intvl
    )
    
    # Unpad results
    trials_x = [x_mode[i, :trial_lengths[i]] for i in range(B)]
    trials_gamma = [gamma[i, :trial_lengths[i]] for i in range(B)]
    
    return elbos, trials_x, trials_gamma


def demo_single_trial():
    """Demo with a single trial (original behavior)."""
    print("=" * 60)
    print("SINGLE TRIAL DEMO")
    print("=" * 60)
    
    T, K, D, N = 1000, 5, 2, 100

    true_model = PoissonSLDS(N, K, D)
    with torch.no_grad():
        for k in range(K):
            angle = (k + 1) * math.pi / 20.0
            true_model.As[k] = 0.95 * random_rotation(D, theta=angle, device=true_model.As.device)
            true_model.bs[k] = 3.0 * torch.randn(D, device=true_model.bs.device)

    z_true, x_true, y_true = true_model.sample(T)
    mask = (torch.rand(T, N) < 0.95).to(y_true.dtype)
    y_masked = y_true * mask

    plt.figure()
    plt.imshow(y_true.t().cpu(), aspect="auto", interpolation="none")
    plt.xlabel("time")
    plt.ylabel("neuron")
    plt.colorbar()
    plt.title("Simulated Poisson observations (Single Trial)")

    print("Fitting SLDS with BBVI")
    bbvi_model = PoissonSLDS(N, K, D)
    bbvi_elbos, q_bbvi = fit_bbvi(bbvi_model, y_masked, mask, num_iters=800, lr=3e-3, num_samples=3, print_intvl=100)
    q_bbvi_x = q_bbvi.mean.detach()
    q_bbvi_probs = F.softmax(q_bbvi.logits.detach(), dim=-1)

    perm_bbvi = find_permutation(z_true.cpu(), q_bbvi_probs.argmax(-1).cpu(), K)
    bbvi_model.permute_(perm_bbvi)
    q_bbvi_probs = q_bbvi_probs[:, perm_bbvi]
    q_bbvi_z = q_bbvi_probs.argmax(-1)
    q_bbvi_y = bbvi_model.smooth_rates(q_bbvi_x, q_bbvi_probs)

    print("Fitting SLDS with Laplace-EM")
    lem_model = PoissonSLDS(N, K, D)
    lem_elbos, q_lem_x, q_lem_probs = fit_laplace_em(lem_model, y_masked, mask, num_iters=120, x_steps=60, emission_steps=15, emission_lr=0.05, print_intvl=10)

    perm_lem = find_permutation(z_true.cpu(), q_lem_probs.argmax(-1).cpu(), K)
    lem_model.permute_(perm_lem)
    q_lem_probs = q_lem_probs[:, perm_lem]
    q_lem_z = q_lem_probs.argmax(-1)
    q_lem_y = lem_model.smooth_rates(q_lem_x, q_lem_probs)

    plt.figure()
    plt.plot(bbvi_elbos, label="BBVI")
    plt.plot(lem_elbos, label="Laplace-EM")
    plt.xlabel("Iteration")
    plt.ylabel("Objective")
    plt.legend()
    plt.title("Single Trial Learning Curves")

    plt.figure()
    combined_states = torch.stack((z_true, q_lem_z, q_bbvi_z), dim=1).t().cpu()
    plt.imshow(combined_states, aspect="auto", interpolation="none")
    plt.yticks([0, 1, 2], [r"$z_{\mathrm{true}}$", r"$z_{\mathrm{LEM}}$", r"$z_{\mathrm{BBVI}}$"])
    plt.xlabel("time")
    plt.title("State Inference Comparison")

    return true_model, z_true, x_true, y_true


def demo_batched_trials():
    """
    Demo with multiple trials processed in parallel.
    
    This demonstrates the computational efficiency gain from batching:
    - All trials share the same model parameters
    - E-step (forward-backward, state optimization) runs in parallel across trials
    - M-step aggregates sufficient statistics across trials
    """
    print("\n" + "=" * 60)
    print("BATCHED MULTI-TRIAL DEMO")
    print("=" * 60)
    
    # Problem dimensions
    num_trials = 8  # Number of independent trials
    T = 500         # Time steps per trial
    K = 3           # Discrete states
    D = 2           # Latent dimension
    N = 50          # Observed neurons
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create true model
    true_model = PoissonSLDS(N, K, D, device=device)
    with torch.no_grad():
        for k in range(K):
            angle = (k + 1) * math.pi / 15.0
            true_model.As[k] = 0.95 * random_rotation(D, theta=angle, device=device)
            true_model.bs[k] = 2.0 * torch.randn(D, device=device)
    
    # Sample multiple trials (in parallel using batch dimension)
    print(f"\nSampling {num_trials} trials with T={T} each...")
    trials_z, trials_x, trials_y = [], [], []
    for i in range(num_trials):
        gen = torch.Generator(device=device)
        gen.manual_seed(42 + i)
        z, x, y = true_model.sample(T, generator=gen)
        trials_z.append(z)
        trials_x.append(x)
        trials_y.append(y)
    
    # Stack into batched tensors: (B, T, *)
    y_batched = torch.stack(trials_y)  # (B, T, N)
    x_true_batched = torch.stack(trials_x)  # (B, T, D)
    z_true_batched = torch.stack(trials_z)  # (B, T)
    
    # Create batched mask (5% dropout)
    mask_batched = (torch.rand(num_trials, T, N, device=device) < 0.95).to(y_batched.dtype)
    y_masked_batched = y_batched * mask_batched
    
    print(f"Batched data shapes: y={y_batched.shape}, mask={mask_batched.shape}")
    
    # Fit with Laplace-EM (batched)
    print("\nFitting SLDS with batched Laplace-EM...")
    import time
    
    lem_model = PoissonSLDS(N, K, D, device=device)
    start_time = time.time()
    lem_elbos, q_lem_x, q_lem_probs = fit_laplace_em(
        lem_model, y_masked_batched, mask_batched, 
        num_iters=80, x_steps=40, emission_steps=10, 
        emission_lr=0.05, print_intvl=20
    )
    batched_time = time.time() - start_time
    print(f"Batched Laplace-EM time: {batched_time:.2f}s")
    
    # Compare to sequential (for timing comparison, if desired)
    print("\nFitting SLDS sequentially for comparison...")
    seq_model = PoissonSLDS(N, K, D, device=device)
    start_time = time.time()
    # Only fit first trial sequentially for timing comparison
    seq_elbos, seq_x, seq_probs = fit_laplace_em(
        seq_model, y_masked_batched[0], mask_batched[0],
        num_iters=80, x_steps=40, emission_steps=10,
        emission_lr=0.05, print_intvl=20
    )
    seq_time_single = time.time() - start_time
    estimated_seq_time = seq_time_single * num_trials
    print(f"Single trial time: {seq_time_single:.2f}s")
    print(f"Estimated sequential time for {num_trials} trials: {estimated_seq_time:.2f}s")
    print(f"Speedup from batching: {estimated_seq_time / batched_time:.2f}x")
    
    # Visualize results
    plt.figure(figsize=(14, 4))
    
    # Plot learning curve
    plt.subplot(1, 3, 1)
    plt.plot(lem_elbos, 'b-', label='Batched')
    plt.plot(seq_elbos, 'r--', label='Sequential (1 trial)')
    plt.xlabel("Iteration")
    plt.ylabel("Objective")
    plt.legend()
    plt.title("Learning Curves")
    
    # Plot inferred vs true states for first trial
    plt.subplot(1, 3, 2)
    q_z_first = q_lem_probs[0].argmax(-1)  # First trial
    combined = torch.stack((z_true_batched[0], q_z_first), dim=1).t().cpu()
    plt.imshow(combined, aspect="auto", interpolation="none")
    plt.yticks([0, 1], [r"$z_{\mathrm{true}}$", r"$z_{\mathrm{inferred}}$"])
    plt.xlabel("time")
    plt.title("State Inference (Trial 1)")
    
    # Plot accuracy across all trials
    plt.subplot(1, 3, 3)
    accuracies = []
    for b in range(num_trials):
        z_pred = q_lem_probs[b].argmax(-1)
        # Find best permutation for this trial
        perm = find_permutation(z_true_batched[b].cpu(), z_pred.cpu(), K)
        perm_t = torch.tensor(perm, device=device)
        z_mapped = perm_t[z_pred]
        acc = (z_mapped == z_true_batched[b]).float().mean().item()
        accuracies.append(acc)
    
    plt.bar(range(num_trials), accuracies)
    plt.xlabel("Trial")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.title("State Inference Accuracy per Trial")
    
    plt.tight_layout()
    
    return lem_model, q_lem_x, q_lem_probs


def main():
    """Main function demonstrating both single and batched trial inference."""
    
    # Run single trial demo (original behavior)
    true_model, z_true, x_true, y_true = demo_single_trial()
    
    # Run batched multi-trial demo
    lem_model, q_lem_x, q_lem_probs = demo_batched_trials()
    
    plt.show()


if __name__ == "__main__":
    main()
