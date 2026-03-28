"""VAE architecture for quark-gluon jet image generation.

Encoder: 5 strided-conv blocks (128->4 spatial), two linear heads for mu/logvar.
Decoder: linear -> reshape -> 5 transposed-conv blocks (4->128 spatial).
Parameterized by latent_dim and base_channels for experiment sweeps.
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 64, base_channels: int = 32):
        super().__init__()
        bc = base_channels
        self.convs = nn.Sequential(
            self._block(3, bc),
            self._block(bc, bc * 2),
            self._block(bc * 2, bc * 4),
            self._block(bc * 4, bc * 8),
            self._block(bc * 8, bc * 16),
        )
        flat_dim = bc * 16 * 4 * 4
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        h = self.convs(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 64, base_channels: int = 32):
        super().__init__()
        bc = base_channels
        self._reshape_ch = bc * 16
        self.fc = nn.Linear(latent_dim, bc * 16 * 4 * 4)
        self.convs = nn.Sequential(
            self._block(bc * 16, bc * 8),
            self._block(bc * 8, bc * 4),
            self._block(bc * 4, bc * 2),
            self._block(bc * 2, bc),
            nn.ConvTranspose2d(bc, 3, 4, 2, 1),
        )

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self._reshape_ch, 4, 4)
        return self.convs(h)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 64, base_channels: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, base_channels)
        self.decoder = Decoder(latent_dim, base_channels)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    @torch.no_grad()
    def sample(self, n: int, device="cpu"):
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)
