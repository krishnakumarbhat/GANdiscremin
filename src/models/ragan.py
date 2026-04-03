"""RaGAN (Jolicoeur-Martineau, 2019) - Relativistic Average GAN."""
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
    """Outputs raw logits for relativistic comparison."""

    def __init__(self, channels=1, img_size=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ds_size = img_size // 8
        self.fc = nn.Linear(256 * ds_size * ds_size, 1)

    def forward(self, x):
        h = self.net(x)
        return self.fc(h.view(h.size(0), -1))


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device):
    """Relativistic average discriminator: D(x_r) - E[D(x_f)] should be high."""
    batch_size = real_imgs.size(0)
    criterion = nn.BCEWithLogitsLoss()
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)

    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z)

    # D scores
    real_logits = D(real_imgs)
    fake_logits = D(fake.detach())

    # Relativistic average: C(x_r) - E[C(x_f)] and C(x_f) - E[C(x_r)]
    d_opt.zero_grad()
    d_loss = (criterion(real_logits - fake_logits.mean(0, keepdim=True), ones) +
              criterion(fake_logits - real_logits.mean(0, keepdim=True), zeros)) / 2
    d_loss.backward()
    d_opt.step()

    # Train G: reverse the relativistic comparison
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z)
    real_logits = D(real_imgs).detach()
    fake_logits = D(fake)
    g_opt.zero_grad()
    g_loss = (criterion(real_logits - fake_logits.mean(0, keepdim=True), zeros) +
              criterion(fake_logits - real_logits.mean(0, keepdim=True), ones)) / 2
    g_loss.backward()
    g_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
