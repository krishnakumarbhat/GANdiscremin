"""InfoGAN (Chen et al., 2016) - Information Maximizing GAN with latent code recovery."""
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=62, channels=1, img_size=32,
                 n_discrete=10, n_continuous=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_discrete = n_discrete
        self.n_continuous = n_continuous
        total_dim = latent_dim + n_discrete + n_continuous
        self.init_size = img_size // 4
        self.fc = nn.Linear(total_dim, 256 * self.init_size * self.init_size)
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

    def forward(self, z, labels=None):
        # z should be the full concatenated input [noise, discrete_code, continuous_code]
        h = self.fc(z).view(-1, 256, self.init_size, self.init_size)
        return self.conv(h)


class Discriminator(nn.Module):
    def __init__(self, channels=1, img_size=32):
        super().__init__()
        self.features = nn.Sequential(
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
        self.feat_dim = 256 * ds_size * ds_size
        self.adv_head = nn.Sequential(nn.Linear(self.feat_dim, 1), nn.Sigmoid())

    def forward(self, x):
        h = self.features(x).view(x.size(0), -1)
        return self.adv_head(h)

    def get_features(self, x):
        return self.features(x).view(x.size(0), -1)


class QNetwork(nn.Module):
    """Auxiliary network to recover latent codes."""

    def __init__(self, feat_dim, n_discrete=10, n_continuous=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LeakyReLU(0.2),
        )
        self.disc_head = nn.Linear(128, n_discrete)
        self.cont_mu = nn.Linear(128, n_continuous)
        self.cont_var = nn.Linear(128, n_continuous)

    def forward(self, feat):
        h = self.fc(feat)
        disc_logits = self.disc_head(h)
        mu = self.cont_mu(h)
        var = torch.exp(self.cont_var(h))
        return disc_logits, mu, var


N_DISCRETE = 10
N_CONTINUOUS = 2
NOISE_DIM = 62
LAMBDA_INFO = 1.0


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device,
               Q=None, q_opt=None):
    batch_size = real_imgs.size(0)
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)
    adv_loss = nn.BCELoss()
    disc_loss = nn.CrossEntropyLoss()

    # Sample noise + codes
    noise = torch.randn(batch_size, NOISE_DIM, device=device)
    disc_code = torch.zeros(batch_size, N_DISCRETE, device=device)
    disc_idx = torch.randint(0, N_DISCRETE, (batch_size,), device=device)
    disc_code.scatter_(1, disc_idx.unsqueeze(1), 1)
    cont_code = torch.randn(batch_size, N_CONTINUOUS, device=device) * 0.5
    z = torch.cat([noise, disc_code, cont_code], dim=1)

    fake = G(z)

    # Train D
    d_opt.zero_grad()
    d_loss = adv_loss(D(real_imgs), ones) + adv_loss(D(fake.detach()), zeros)
    d_loss.backward()
    d_opt.step()

    # Train G + Q
    g_opt.zero_grad()
    if q_opt is not None:
        q_opt.zero_grad()
    fake = G(z)
    g_loss = adv_loss(D(fake), ones)

    # Info loss
    if Q is not None:
        feats = D.get_features(fake)
        disc_pred, mu, var = Q(feats)
        info_loss = disc_loss(disc_pred, disc_idx)
        # Gaussian NLL for continuous codes
        info_loss += 0.5 * torch.mean(
            torch.log(var + 1e-6) + (cont_code - mu) ** 2 / (var + 1e-6)
        )
        total_loss = g_loss + LAMBDA_INFO * info_loss
    else:
        total_loss = g_loss

    total_loss.backward()
    g_opt.step()
    if q_opt is not None:
        q_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": total_loss.item()}
