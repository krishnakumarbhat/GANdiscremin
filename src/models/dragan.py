"""DRAGAN (Kodali et al., 2017) - Deep Regret Analytic GAN with local gradient penalty."""
import torch
import torch.nn as nn
import torch.autograd as autograd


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
        self.fc = nn.Sequential(
            nn.Linear(256 * ds_size * ds_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.net(x)
        return self.fc(h.view(h.size(0), -1))


LAMBDA_GP = 10


def _local_gradient_penalty(D, real_imgs, device):
    """GP around real data manifold (not interpolated like WGAN-GP)."""
    perturbation = 0.5 * real_imgs.std() * torch.rand_like(real_imgs)
    perturbed = (real_imgs + perturbation).requires_grad_(True)
    d_perturbed = D(perturbed)
    grads = autograd.grad(
        outputs=d_perturbed, inputs=perturbed,
        grad_outputs=torch.ones_like(d_perturbed),
        create_graph=True, retain_graph=True
    )[0]
    grads = grads.view(grads.size(0), -1)
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device):
    batch_size = real_imgs.size(0)
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)
    criterion = nn.BCELoss()

    # Train D
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z).detach()
    d_opt.zero_grad()
    gp = _local_gradient_penalty(D, real_imgs, device)
    d_loss = criterion(D(real_imgs), ones) + criterion(D(fake), zeros) + LAMBDA_GP * gp
    d_loss.backward()
    d_opt.step()

    # Train G
    z = torch.randn(batch_size, latent_dim, device=device)
    g_opt.zero_grad()
    g_loss = criterion(D(G(z)), ones)
    g_loss.backward()
    g_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
