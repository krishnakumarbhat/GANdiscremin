"""ACGAN (Odena et al., 2017) - Auxiliary Classifier GAN: D also classifies."""
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=1, img_size=32, num_classes=10):
        super().__init__()
        self.img_size = img_size
        self.channels = channels
        self.label_emb = nn.Embedding(num_classes, latent_dim)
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

    def forward(self, z, labels=None):
        if labels is None:
            labels = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        emb = self.label_emb(labels)
        h = self.fc(z * emb).view(-1, 256, self.init_size, self.init_size)
        return self.conv(h)


class Discriminator(nn.Module):
    """Outputs both validity (real/fake) and class prediction."""

    def __init__(self, channels=1, img_size=32, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ds_size = img_size // 8
        feat_dim = 256 * ds_size * ds_size
        self.adv_head = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
        self.cls_head = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_class=False):
        h = self.features(x).view(x.size(0), -1)
        validity = self.adv_head(h)
        if return_class:
            cls = self.cls_head(h)
            return validity, cls
        return validity


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device, labels=None):
    batch_size = real_imgs.size(0)
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)
    adv_loss = nn.BCELoss()
    cls_loss = nn.CrossEntropyLoss()

    if labels is None:
        labels = torch.randint(0, 10, (batch_size,), device=device)

    # Train D
    z = torch.randn(batch_size, latent_dim, device=device)
    gen_labels = torch.randint(0, 10, (batch_size,), device=device)
    fake = G(z, gen_labels).detach()

    d_opt.zero_grad()
    real_valid, real_cls = D(real_imgs, return_class=True)
    fake_valid, fake_cls = D(fake, return_class=True)
    d_loss = (adv_loss(real_valid, ones) + adv_loss(fake_valid, zeros) +
              cls_loss(real_cls, labels) + cls_loss(fake_cls, gen_labels))
    d_loss.backward()
    d_opt.step()

    # Train G
    z = torch.randn(batch_size, latent_dim, device=device)
    gen_labels = torch.randint(0, 10, (batch_size,), device=device)
    g_opt.zero_grad()
    fake = G(z, gen_labels)
    validity, cls_pred = D(fake, return_class=True)
    g_loss = adv_loss(validity, ones) + cls_loss(cls_pred, gen_labels)
    g_loss.backward()
    g_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
