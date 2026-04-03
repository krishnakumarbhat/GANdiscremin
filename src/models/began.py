"""BEGAN (Berthelot et al., 2017) - Boundary Equilibrium GAN with autoencoder discriminator."""
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=1, img_size=32):
        super().__init__()
        self.init_size = img_size // 4
        self.fc = nn.Linear(latent_dim, 256 * self.init_size * self.init_size)
        self.conv = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, channels, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, self.init_size, self.init_size)
        return self.conv(h)


class Discriminator(nn.Module):
    """Autoencoder-based discriminator. Loss = reconstruction error."""

    def __init__(self, channels=1, img_size=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ds_size = img_size // 8
        self.fc_enc = nn.Linear(256 * ds_size * ds_size, 64)
        self.fc_dec = nn.Linear(64, 256 * ds_size * ds_size)
        self.ds_size = ds_size
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, channels, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.encoder(x).view(x.size(0), -1)
        z = self.fc_enc(h)
        h = self.fc_dec(z).view(-1, 256, self.ds_size, self.ds_size)
        recon = self.decoder(h)
        return torch.mean(torch.abs(x - recon), dim=[1, 2, 3])


GAMMA = 0.5  # Diversity ratio
LAMBDA_K = 0.001  # Learning rate for k


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device,
               _state={"k": 0.0}):
    batch_size = real_imgs.size(0)
    k = _state["k"]

    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z).detach()

    # D loss
    d_opt.zero_grad()
    d_real = D(real_imgs).mean()
    d_fake = D(fake).mean()
    d_loss = d_real - k * d_fake
    d_loss.backward()
    d_opt.step()

    # G loss
    z = torch.randn(batch_size, latent_dim, device=device)
    g_opt.zero_grad()
    g_loss = D(G(z)).mean()
    g_loss.backward()
    g_opt.step()

    # Update k (proportional control)
    balance = (GAMMA * d_real.item() - g_loss.item())
    _state["k"] = max(0, min(1, k + LAMBDA_K * balance))

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
