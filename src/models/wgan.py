"""WGAN (Arjovsky et al., 2017) - Wasserstein GAN with weight clipping."""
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


class Critic(nn.Module):
    """WGAN uses a critic (no sigmoid) instead of a discriminator."""

    def __init__(self, channels=1, img_size=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ds_size = img_size // 8
        self.fc = nn.Linear(256 * ds_size * ds_size, 1)

    def forward(self, x):
        h = self.net(x)
        return self.fc(h.view(h.size(0), -1))


# Alias for unified interface
Discriminator = Critic

N_CRITIC = 5
CLIP_VALUE = 0.01


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device,
               _step_count=[0]):
    """Train with Wasserstein loss + weight clipping. D trains N_CRITIC times per G step."""
    batch_size = real_imgs.size(0)
    _step_count[0] += 1

    # Train Critic
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z).detach()
    d_opt.zero_grad()
    d_loss = -torch.mean(D(real_imgs)) + torch.mean(D(fake))
    d_loss.backward()
    d_opt.step()

    # Weight clipping
    for p in D.parameters():
        p.data.clamp_(-CLIP_VALUE, CLIP_VALUE)

    g_loss_val = 0.0
    # Train G every N_CRITIC steps
    if _step_count[0] % N_CRITIC == 0:
        z = torch.randn(batch_size, latent_dim, device=device)
        g_opt.zero_grad()
        g_loss = -torch.mean(D(G(z)))
        g_loss.backward()
        g_opt.step()
        g_loss_val = g_loss.item()

    return {"d_loss": d_loss.item(), "g_loss": g_loss_val}
