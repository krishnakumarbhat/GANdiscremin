"""DCGAN (Radford et al., 2016) - Deep Convolutional GAN with strided convolutions."""
import torch
import torch.nn as nn


def _weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=1, img_size=32):
        super().__init__()
        self.init_size = img_size // 4
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * self.init_size * self.init_size),
        )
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
        self.apply(_weights_init)

    def forward(self, z):
        h = self.fc(z).view(-1, 256, self.init_size, self.init_size)
        return self.conv(h)


class Discriminator(nn.Module):
    def __init__(self, channels=1, img_size=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ds_size = img_size // 8
        self.fc = nn.Sequential(
            nn.Linear(256 * ds_size * ds_size, 1),
            nn.Sigmoid(),
        )
        self.apply(_weights_init)

    def forward(self, x):
        h = self.net(x)
        return self.fc(h.view(h.size(0), -1))


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device):
    batch_size = real_imgs.size(0)
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)
    criterion = nn.BCELoss()

    # Train D
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z).detach()
    d_opt.zero_grad()
    d_loss = criterion(D(real_imgs), ones) + criterion(D(fake), zeros)
    d_loss.backward()
    d_opt.step()

    # Train G
    z = torch.randn(batch_size, latent_dim, device=device)
    g_opt.zero_grad()
    g_loss = criterion(D(G(z)), ones)
    g_loss.backward()
    g_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
