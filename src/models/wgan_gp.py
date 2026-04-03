"""WGAN-GP (Gulrajani et al., 2017) - WGAN with Gradient Penalty instead of clipping."""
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


class Critic(nn.Module):
    """No batch norm in critic (incompatible with GP)."""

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


Discriminator = Critic

LAMBDA_GP = 10
N_CRITIC = 5


def _gradient_penalty(D, real, fake, device):
    alpha = torch.rand(real.size(0), 1, 1, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interp = D(interpolated)
    grads = autograd.grad(
        outputs=d_interp, inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True, retain_graph=True
    )[0]
    grads = grads.view(grads.size(0), -1)
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device,
               _step_count=[0]):
    batch_size = real_imgs.size(0)
    _step_count[0] += 1

    # Train Critic
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z).detach()
    d_opt.zero_grad()
    gp = _gradient_penalty(D, real_imgs, fake, device)
    d_loss = -torch.mean(D(real_imgs)) + torch.mean(D(fake)) + LAMBDA_GP * gp
    d_loss.backward()
    d_opt.step()

    g_loss_val = 0.0
    if _step_count[0] % N_CRITIC == 0:
        z = torch.randn(batch_size, latent_dim, device=device)
        g_opt.zero_grad()
        g_loss = -torch.mean(D(G(z)))
        g_loss.backward()
        g_opt.step()
        g_loss_val = g_loss.item()

    return {"d_loss": d_loss.item(), "g_loss": g_loss_val}
