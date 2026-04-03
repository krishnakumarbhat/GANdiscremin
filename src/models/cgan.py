"""CGAN (Mirza & Osindero, 2014) - Conditional GAN with class labels."""
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=1, img_size=32, num_classes=10):
        super().__init__()
        self.img_size = img_size
        self.channels = channels
        self.label_emb = nn.Embedding(num_classes, num_classes)
        input_dim = latent_dim + num_classes
        output_dim = channels * img_size * img_size
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, output_dim),
            nn.Tanh(),
        )

    def forward(self, z, labels=None):
        if labels is None:
            labels = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        emb = self.label_emb(labels)
        x = torch.cat([z, emb], dim=1)
        return self.net(x).view(-1, self.channels, self.img_size, self.img_size)


class Discriminator(nn.Module):
    def __init__(self, channels=1, img_size=32, num_classes=10):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        input_dim = channels * img_size * img_size + num_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, labels):
        flat = x.view(x.size(0), -1)
        emb = self.label_emb(labels)
        return self.net(torch.cat([flat, emb], dim=1))


def train_step(G, D, g_opt, d_opt, real_imgs, latent_dim, device, labels=None):
    batch_size = real_imgs.size(0)
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)
    criterion = nn.BCELoss()

    if labels is None:
        labels = torch.randint(0, 10, (batch_size,), device=device)

    # Train D
    z = torch.randn(batch_size, latent_dim, device=device)
    fake = G(z, labels).detach()
    d_opt.zero_grad()
    d_loss = criterion(D(real_imgs, labels), ones) + criterion(D(fake, labels), zeros)
    d_loss.backward()
    d_opt.step()

    # Train G
    z = torch.randn(batch_size, latent_dim, device=device)
    gen_labels = torch.randint(0, 10, (batch_size,), device=device)
    g_opt.zero_grad()
    g_loss = criterion(D(G(z, gen_labels), gen_labels), ones)
    g_loss.backward()
    g_opt.step()

    return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}
