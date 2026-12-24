"""Experiment runner: trains each GAN, computes metrics, saves artifacts."""
import os
import sys
import time
import json
import torch
import importlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_loader import get_fashion_mnist
from src.utils.metrics import train_classifier, compute_fid, compute_inception_score
from src.utils.visualization import (
    save_generated_images, save_conditional_images,
    plot_training_curves, plot_comparison_report,
)

# All GAN variants to experiment with
GAN_CONFIGS = [
    {"name": "Vanilla GAN",   "module": "src.models.vanilla_gan",  "conditional": False},
    {"name": "DCGAN",          "module": "src.models.dcgan",        "conditional": False},
    {"name": "WGAN",           "module": "src.models.wgan",         "conditional": False},
    {"name": "WGAN-GP",        "module": "src.models.wgan_gp",      "conditional": False},
    {"name": "CGAN",           "module": "src.models.cgan",         "conditional": True},
    {"name": "LSGAN",          "module": "src.models.lsgan",        "conditional": False},
    {"name": "SNGAN",          "module": "src.models.sngan",        "conditional": False},
    {"name": "ACGAN",          "module": "src.models.acgan",        "conditional": True},
    {"name": "BEGAN",          "module": "src.models.began",        "conditional": False},
    {"name": "DRAGAN",         "module": "src.models.dragan",       "conditional": False},
    {"name": "RaGAN",          "module": "src.models.ragan",        "conditional": False},
    {"name": "HingeGAN",       "module": "src.models.hingegan",     "conditional": False},
    {"name": "EBGAN",          "module": "src.models.ebgan",        "conditional": False},
]


class AnyClass(torch.nn.Module):
    """Give a conditional generator random classes, as the real pictures have them.

    Without labels it draws class 0 only.
    """

    def __init__(self, generator, num_classes):
        super().__init__()
        self.generator = generator
        self.num_classes = num_classes

    def forward(self, z):
        return self.generator(z, torch.randint(0, self.num_classes, (len(z),), device=z.device))


def run_single_experiment(config, dataloader, channels, img_size, num_classes,
                          device, classifier, latent_dim=100, epochs=15,
                          batch_size=64, lr=2e-4, output_root="outputs",
                          max_batches=100):
    """Train one GAN variant and return metrics."""
    name = config["name"]
    mod = importlib.import_module(config["module"])
    out_dir = os.path.join(output_root, name.replace(" ", "_").replace("-", "_"))
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training: {name}")
    print(f"{'='*60}")

    # InfoGAN has different latent dim
    is_infogan = "infogan" in config["module"]
    effective_latent = 62 if is_infogan else latent_dim

    # Build models
    if config["conditional"]:
        G = mod.Generator(effective_latent, channels, img_size, num_classes).to(device)
        D = mod.Discriminator(channels, img_size, num_classes).to(device)
    else:
        G = mod.Generator(effective_latent, channels, img_size).to(device)
        D = mod.Discriminator(channels, img_size).to(device)

    # Use RMSprop for WGAN, Adam for everything else
    is_wgan = "wgan" in config["module"] and "wgan_gp" not in config["module"]
    if is_wgan:
        g_opt = torch.optim.RMSprop(G.parameters(), lr=5e-5)
        d_opt = torch.optim.RMSprop(D.parameters(), lr=5e-5)
    else:
        g_opt = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
        d_opt = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    # InfoGAN extra Q network
    Q, q_opt = None, None
    if is_infogan:
        Q = mod.QNetwork(D.feat_dim).to(device)
        q_opt = torch.optim.Adam(Q.parameters(), lr=lr, betas=(0.5, 0.999))

    losses = {"d_loss": [], "g_loss": []}
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_d, epoch_g, n_batches = 0.0, 0.0, 0
        for batch_idx, (real_imgs, labels) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)

            # Build kwargs
            kwargs = {}
            if config["conditional"]:
                kwargs["labels"] = labels
            if is_infogan:
                kwargs["Q"] = Q
                kwargs["q_opt"] = q_opt

            step_losses = mod.train_step(
                G, D, g_opt, d_opt, real_imgs, effective_latent, device, **kwargs
            )
            epoch_d += step_losses["d_loss"]
            epoch_g += step_losses["g_loss"]
            n_batches += 1

        avg_d = epoch_d / max(n_batches, 1)
        avg_g = epoch_g / max(n_batches, 1)
        losses["d_loss"].append(avg_d)
        losses["g_loss"].append(avg_g)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | D: {avg_d:.4f} | G: {avg_g:.4f}")
            if config["conditional"]:
                # For conditional, use unconditional wrapper for image saving
                class _UncondWrapper(torch.nn.Module):
                    def __init__(self, gen):
                        super().__init__()
                        self.gen = gen
                    def forward(self, z):
                        return self.gen(z)
                save_generated_images(
                    _UncondWrapper(G), effective_latent, device, epoch, out_dir,
                    channels=channels
                )
            else:
                save_generated_images(
                    G, effective_latent, device, epoch, out_dir, channels=channels
                )

    train_time = time.time() - start_time
    print(f"  Training completed in {train_time:.1f}s")

    # Save loss curves
    plot_training_curves(losses, out_dir, name)

    eval_G = AnyClass(G, num_classes) if config["conditional"] else G

    print("  Computing FID...")
    fid, fid_floor = compute_fid(eval_G, effective_latent, device, classifier, dataloader)
    print(f"  FID: {fid:.3f} (real against real: {fid_floor:.3f})")

    print("  Computing IS...")
    is_mean, is_std = compute_inception_score(
        eval_G, effective_latent, device, classifier
    )
    print(f"  IS: {is_mean:.2f} ± {is_std:.2f}")

    # Save final model
    torch.save(G.state_dict(), os.path.join(out_dir, "generator.pth"))
    torch.save(D.state_dict(), os.path.join(out_dir, "discriminator.pth"))

    result = {
        "name": name,
        "fid": fid,
        "fid_floor": fid_floor,
        "is_mean": is_mean,
        "is_std": is_std,
        "train_time": train_time,
        "final_d_loss": losses["d_loss"][-1],
        "final_g_loss": losses["g_loss"][-1],
        "epochs": epochs,
        "losses": losses,
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({k: v for k, v in result.items() if k != "losses"}, f, indent=2)

    return result


def run_all_experiments(epochs=15, batch_size=64, latent_dim=100,
                        output_root="outputs", device=None, max_batches=100):
    """Run all GAN experiments sequentially."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    print(f"Device: {device}")

    print("Loading Fashion-MNIST...")
    dataloader, channels, img_size, num_classes = get_fashion_mnist(
        batch_size=batch_size, img_size=32
    )

    print("Training evaluation classifier (2 epochs)...")
    classifier = train_classifier(
        dataloader, channels, img_size, num_classes, device, epochs=2
    )
    print("Classifier ready.\n")

    all_results = []
    for config in GAN_CONFIGS:
        try:
            result = run_single_experiment(
                config, dataloader, channels, img_size, num_classes,
                device, classifier, latent_dim=latent_dim,
                epochs=epochs, batch_size=batch_size,
                output_root=output_root, max_batches=max_batches,
            )
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR training {config['name']}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                "name": config["name"], "fid": float("inf"),
                "is_mean": 0, "is_std": 0, "train_time": 0,
                "final_d_loss": 0, "final_g_loss": 0, "epochs": 0,
            })

    # Save master results
    summary = [{k: v for k, v in r.items() if k != "losses"} for r in all_results]
    with open(os.path.join(output_root, "all_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Comparison plot
    plot_comparison_report(all_results, output_root)

    print("\n" + "=" * 60)
    print("  ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"\n{'Model':<20} {'FID':>8} {'IS':>10} {'Time(s)':>10}")
    print("-" * 50)
    for r in sorted(all_results, key=lambda x: x["fid"]):
        print(f"{r['name']:<20} {r['fid']:>8.3f} {r['is_mean']:>6.2f}±{r['is_std']:.2f} {r['train_time']:>8.1f}s")

    return all_results
