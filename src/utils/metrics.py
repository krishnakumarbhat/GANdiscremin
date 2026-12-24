"""Evaluation metrics: FID and Inception Score approximations for grayscale images."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
                            n_samples=5000, batch_size=500, n_splits=10):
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


def pooled_features(classifier, images):
    """128 averaged features for each picture."""
    return classifier.net(images).mean((2, 3)).double().cpu().numpy()


def frechet_distance(a, b):
    """Frechet distance between two feature tables (rows are pictures)."""
    for table in (a, b):
        if len(table) <= table.shape[1]:
            raise ValueError(f"{len(table)} pictures are too few for {table.shape[1]} features: "
                             "the covariance is singular and the distance is mostly error")
    diff = a.mean(0) - b.mean(0)
    sigma_a, sigma_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # trace(sqrtm(A B)) is the sum of the roots of the eigenvalues of A B
    roots = np.sqrt(np.clip(np.linalg.eigvals(sigma_a @ sigma_b).real, 0, None)).sum()
    return float(diff @ diff + np.trace(sigma_a) + np.trace(sigma_b) - 2 * roots)


@torch.no_grad()
def real_features(classifier, dataloader, device, n_samples):
    """Features of the first `n_samples` pictures the loader gives."""
    tables, count = [], 0
    for images, _ in dataloader:
        tables.append(pooled_features(classifier, images.to(device)))
        count += len(images)
        if count >= n_samples:
            break
    return np.concatenate(tables)[:n_samples]


@torch.no_grad()
def compute_fid(generator, latent_dim, device, classifier, dataloader,
                n_samples=10000, batch_size=500):
    """Distance of generated pictures to real ones, and its floor.

    The floor is the distance between two halves of the real pictures. A model
    cannot be better than that, and differences of its size mean nothing.
    The features come from a small classifier for this dataset, so the numbers
    cannot be compared with FID values from papers.
    """
    generator.eval()
    classifier.eval()
    real = real_features(classifier, dataloader, device, 2 * n_samples)
    fake = np.concatenate([
        pooled_features(classifier, generator(torch.randn(min(batch_size, n_samples - i), latent_dim, device=device)))
        for i in range(0, n_samples, batch_size)
    ])
    half = len(real) // 2
    return frechet_distance(real[:half], fake), frechet_distance(real[:half], real[half:])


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
