import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)

# Set parameters
T = 1000   # time steps
K = 5      # discrete states
D = 2      # latent dims
N = 100    # observed dims

# ---------
# Utilities
# ---------
def random_rotation(D, theta=None):
    """Generate a random rotation matrix."""
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    if theta is not None:
        R = torch.tensor([[torch.cos(theta), -torch.sin(theta)],
                          [torch.sin(theta), torch.cos(theta)]])
        if D == 2:
            return R
    return Q

def softplus(x):  # smooth nonnegativity link
    return torch.log1p(torch.exp(x))

# ------------
# SLDS Model
# ------------
class SLDS(nn.Module):
    def __init__(self, N, K, D):
        super().__init__()
        self.N, self.K, self.D = N, K, D

        # Dynamics parameters for each discrete state
        self.As = nn.Parameter(torch.stack([
            0.95 * random_rotation(D, theta=(k+1)*torch.pi/20) for k in range(K)
        ]))  # (K, D, D)
        self.bs = nn.Parameter(torch.randn(K, D) * 3)

        # Emission parameters
        self.Cs = nn.Parameter(torch.randn(K, N, D) / D**0.5)
        self.ds = nn.Parameter(torch.zeros(K, N))

    def forward_dynamics(self, z, x_prev):
        """Compute next latent state given z and previous x."""
        A = self.As[z]
        b = self.bs[z]
        return A @ x_prev + b

    def emission_rate(self, z, x):
        """Compute Poisson rate λ = softplus(Cx + d)."""
        C = self.Cs[z]
        d = self.ds[z]
        rate = softplus(C @ x + d)
        return rate

    def sample(self, T):
        """Generate synthetic sequence."""
        x = torch.zeros(T, self.D)
        z = torch.zeros(T, dtype=torch.long)
        y = torch.zeros(T, self.N)

        z[0] = torch.randint(0, self.K, (1,))
        x[0] = torch.randn(self.D)
        y[0] = torch.poisson(self.emission_rate(z[0], x[0]))

        for t in range(1, T):
            z[t] = torch.randint(0, self.K, (1,))  # random switching for now
            x[t] = self.forward_dynamics(z[t], x[t-1])
            y[t] = torch.poisson(self.emission_rate(z[t], x[t]))

        return z, x, y


# ------------------
# Generate data
# ------------------
true_slds = SLDS(N, K, D)
z_true, x_true, y_true = true_slds.sample(T)

mask = (torch.rand(T, N) < 0.95)
y_masked = y_true * mask

plt.imshow(y_true.T, aspect="auto")
plt.xlabel("time")
plt.ylabel("neuron")
plt.colorbar()
plt.show()

# ------------------
# Variational Inference (simplified BBVI)
# ------------------
class VariationalPosterior(nn.Module):
    """Simple mean-field Gaussian over latent x_t"""
    def __init__(self, T, D):
        super().__init__()
        self.mean = nn.Parameter(torch.randn(T, D))
        self.logvar = nn.Parameter(torch.zeros(T, D))

    def rsample(self):
        eps = torch.randn_like(self.mean)
        return self.mean + torch.exp(0.5 * self.logvar) * eps

def elbo(slds, q, y, mask):
    """Compute ELBO (simplified, for demonstration)."""
    x_samp = q.rsample()
    log_likelihood = 0.0
    for t in range(T):
        z_t = torch.randint(0, slds.K, (1,)).item()
        rate = slds.emission_rate(z_t, x_samp[t])
        y_pred = torch.clamp(rate, min=1e-5)
        ll = torch.sum(mask[t] * (y[t] * torch.log(y_pred) - y_pred))
        log_likelihood += ll
    kl = -0.5 * torch.sum(1 + q.logvar - q.mean.pow(2) - q.logvar.exp())
    return (log_likelihood - kl) / T

# Fit with BBVI
q = VariationalPosterior(T, D)
optimizer = torch.optim.Adam(list(q.parameters()) + list(true_slds.parameters()), lr=1e-2)
elbos = []

for i in range(300):
    optimizer.zero_grad()
    loss = -elbo(true_slds, q, y_masked, mask)
    loss.backward()
    optimizer.step()
    elbos.append(-loss.item())
    if i % 50 == 0:
        print(f"Iter {i}: ELBO={elbos[-1]:.2f}")

plt.plot(elbos)
plt.xlabel("Iteration")
plt.ylabel("ELBO")
plt.show()