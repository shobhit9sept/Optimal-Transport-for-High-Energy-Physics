"""Loss functions and beta scheduling for VAE training.

VAELoss: configurable reconstruction (mse / weighted_mse / huber) + KL divergence.
BetaScheduler: constant / linear_warmup / cyclical beta schedules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAELoss(nn.Module):
    """total_loss = recon_weight * recon_loss + beta * kl_loss"""

    def __init__(self, recon_type="mse", recon_weight=1.0,
                 weighted_mse_factor=10.0, huber_delta=1.0,
                 bg_values=None):
        super().__init__()
        self.recon_type = recon_type
        self.recon_weight = recon_weight
        self.weighted_mse_factor = weighted_mse_factor
        self.huber_delta = huber_delta
        if bg_values is not None:
            self.register_buffer("bg_values", bg_values.view(1, -1, 1, 1))
        else:
            self.bg_values = None

    def _recon(self, x_recon, x):
        if self.recon_type == "mse":
            return F.mse_loss(x_recon, x)
        if self.recon_type == "weighted_mse":
            sq = (x_recon - x).pow(2)
            if self.bg_values is not None:
                is_signal = (x - self.bg_values).abs() > 0.1
            else:
                is_signal = x.abs() > 1e-6
            w = torch.where(is_signal, self.weighted_mse_factor, 1.0)
            return (sq * w).mean()
        if self.recon_type == "huber":
            return F.smooth_l1_loss(x_recon, x, beta=self.huber_delta)
        raise ValueError(f"Unknown recon_type: {self.recon_type}")

    @staticmethod
    def _kl(mu, logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def forward(self, x_recon, x, mu, logvar, beta=1.0):
        recon = self._recon(x_recon, x)
        kl = self._kl(mu, logvar)
        return self.recon_weight * recon + beta * kl, recon, kl


class BetaScheduler:
    """Controls the KL weight beta over training epochs."""

    def __init__(self, schedule="constant", beta_target=1.0,
                 warmup_epochs=10, cycle_epochs=10):
        self.schedule = schedule
        self.beta_target = beta_target
        self.warmup_epochs = warmup_epochs
        self.cycle_epochs = cycle_epochs

    def __call__(self, epoch):
        if self.schedule == "constant":
            return self.beta_target
        if self.schedule == "linear_warmup":
            t = min(1.0, epoch / max(1, self.warmup_epochs))
            return t * self.beta_target
        if self.schedule == "cyclical":
            pos = epoch % self.cycle_epochs
            t = min(1.0, pos / max(1, self.cycle_epochs // 2))
            return t * self.beta_target
        raise ValueError(f"Unknown schedule: {self.schedule}")
