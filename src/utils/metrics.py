"""Evaluation metrics: FID and Inception Score approximations for grayscale images."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


class SimpleClassifier(nn.Module):
    """Lightweight classifier for computing IS/FID on small grayscale images."""

    def __init__(self, channels=1, img_size=32, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        feat_size = img_size // 8
        self.fc = nn.Linear(128 * feat_size * feat_size, num_classes)

    def features(self, x):
        h = self.net(x)
        return h.view(h.size(0), -1)

    def forward(self, x):
        return self.fc(self.features(x))


def compute_inception_score(generator, latent_dim, device, classifier,
                            n_samples=1000, batch_size=64, n_splits=10):
    """Compute IS using a pretrained simple classifier."""
    generator.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            bs = min(batch_size, n_samples - i)
            z = torch.randn(bs, latent_dim, device=device)
            fake = generator(z)
            logits = classifier(fake)
            probs = F.softmax(logits, dim=1)
            all_preds.append(probs.cpu().numpy())
    all_preds = np.concatenate(all_preds, axis=0)

    scores = []
    chunk = len(all_preds) // n_splits
    for k in range(n_splits):
        part = all_preds[k * chunk:(k + 1) * chunk]
        py = np.mean(part, axis=0, keepdims=True)
        kl = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def compute_fid(generator, latent_dim, device, classifier, dataloader,
                n_samples=1000, batch_size=64):
    """Compute FID between real and generated feature distributions."""
    generator.eval()
    classifier.eval()

    # Real features
    real_feats = []
    count = 0
    with torch.no_grad():
        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            feats = classifier.features(imgs)
            real_feats.append(feats.cpu().numpy())
            count += imgs.size(0)
            if count >= n_samples:
                break
    real_feats = np.concatenate(real_feats, axis=0)[:n_samples]

    # Fake features
    fake_feats = []
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            bs = min(batch_size, n_samples - i)
            z = torch.randn(bs, latent_dim, device=device)
            fake = generator(z)
            feats = classifier.features(fake)
            fake_feats.append(feats.cpu().numpy())
    fake_feats = np.concatenate(fake_feats, axis=0)

    # Stats
    mu_r, sigma_r = np.mean(real_feats, axis=0), np.cov(real_feats, rowvar=False)
    mu_f, sigma_f = np.mean(fake_feats, axis=0), np.cov(fake_feats, rowvar=False)

    diff = mu_r - mu_f
    covmean, _ = linalg.sqrtm(sigma_r @ sigma_f, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff @ diff + np.trace(sigma_r + sigma_f - 2 * covmean)
    return float(fid)


def train_classifier(dataloader, channels, img_size, num_classes, device, epochs=5):
    """Train the simple classifier on real data for metric computation."""
    clf = SimpleClassifier(channels, img_size, num_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    clf.train()
    for epoch in range(epochs):
        for batch_idx, (imgs, labels) in enumerate(dataloader):
            if batch_idx >= 50:
                break
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss = criterion(clf(imgs), labels)
            loss.backward()
            opt.step()
    clf.eval()
    return clf
