"""Dataset loading utilities for GAN experiments."""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_fashion_mnist(batch_size=64, img_size=32):
    """Load Fashion-MNIST normalized to [-1, 1], resized to img_size."""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    dataset = datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=True, pin_memory=False
    )
    return loader, 1, img_size, 10  # channels, size, num_classes


def get_mnist(batch_size=64, img_size=32):
    """Load MNIST normalized to [-1, 1], resized to img_size."""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=True, pin_memory=False
    )
    return loader, 1, img_size, 10


def get_cifar10(batch_size=64, img_size=32):
    """Load CIFAR-10 normalized to [-1, 1]."""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=True, pin_memory=False
    )
    return loader, 3, img_size, 10
