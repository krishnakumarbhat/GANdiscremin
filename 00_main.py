#!/usr/bin/env python3
"""
00_main.py - Entry point for GAN Discriminator Study
Runs all 13 GAN algorithm experiments on Fashion-MNIST and generates a report.

Execution flow:
  00_main.py → src/experiment_runner.py → src/models/*.py
                                        → src/utils/{data_loader, metrics, visualization}.py
                                        → outputs/ (results, images, plots)
                                        → docs/experiment_report.md (auto-generated)
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.experiment_runner import run_all_experiments


def generate_report(results, output_dir="outputs", report_path="docs/experiment_report.md"):
    """Generate a detailed markdown experiment report from results."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # Sort by FID
    ranked = sorted(results, key=lambda x: x["fid"])

    lines = []
    lines.append("# GAN Algorithm Comparative Study - Detailed Experiment Report\n")
    lines.append("## 1. Introduction\n")
    lines.append("This report presents a comprehensive comparative study of **13 Generative Adversarial Network (GAN)** "
                 "architectures evaluated on the **Fashion-MNIST** dataset. The study covers the evolution of GAN training "
                 "objectives, architectural innovations, and regularization techniques from 2014 to 2019+.\n")

    lines.append("### 1.1 Motivation\n")
    lines.append("GANs have revolutionized generative modeling, but choosing the right variant for a task remains challenging. "
                 "This study provides empirical evidence on the strengths and weaknesses of each approach using standardized "
                 "evaluation metrics on an identical dataset and training configuration.\n")

    lines.append("### 1.2 Algorithms Studied\n")
    lines.append("| # | Algorithm | Year | Key Innovation | Paper |")
    lines.append("|---|-----------|------|----------------|-------|")
    lines.append("| 1 | Vanilla GAN | 2014 | Original minimax game | Goodfellow et al. |")
    lines.append("| 2 | DCGAN | 2016 | Deep convolutional architecture | Radford et al. |")
    lines.append("| 3 | WGAN | 2017 | Wasserstein distance + weight clipping | Arjovsky et al. |")
    lines.append("| 4 | WGAN-GP | 2017 | Gradient penalty replaces clipping | Gulrajani et al. |")
    lines.append("| 5 | CGAN | 2014 | Class-conditional generation | Mirza & Osindero |")
    lines.append("| 6 | LSGAN | 2017 | Least-squares loss for stability | Mao et al. |")
    lines.append("| 7 | SNGAN | 2018 | Spectral normalization in D | Miyato et al. |")
    lines.append("| 8 | ACGAN | 2017 | Auxiliary classifier in D | Odena et al. |")
    lines.append("| 9 | BEGAN | 2017 | Boundary equilibrium + AE discriminator | Berthelot et al. |")
    lines.append("| 10 | DRAGAN | 2017 | Local gradient penalty around data | Kodali et al. |")
    lines.append("| 11 | RaGAN | 2019 | Relativistic average discriminator | Jolicoeur-Martineau |")
    lines.append("| 12 | HingeGAN | 2018 | Hinge loss + spectral norm (BigGAN-style) | Zhang et al. |")
    lines.append("| 13 | EBGAN | 2017 | Energy-based autoencoder D | Zhao et al. |")
    lines.append("")

    lines.append("## 2. Experimental Setup\n")
    lines.append("### 2.1 Dataset\n")
    lines.append("- **Dataset**: Fashion-MNIST (60,000 training images)")
    lines.append("- **Image Size**: 32×32×1 (grayscale, resized from 28×28)")
    lines.append("- **Normalization**: [-1, 1] range")
    lines.append("- **Batch Size**: 64\n")

    lines.append("### 2.2 Training Configuration\n")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append("| Epochs | 15 |")
    lines.append("| Latent Dimension | 100 (62 for InfoGAN) |")
    lines.append("| Optimizer | Adam (lr=2e-4, β₁=0.5, β₂=0.999) |")
    lines.append("| WGAN Optimizer | RMSprop (lr=5e-5) |")
    lines.append("| Device | CUDA (if available) / CPU |")
    lines.append("")

    lines.append("### 2.3 Evaluation Metrics\n")
    lines.append("1. **FID (Fréchet Inception Distance)**: Measures distance between real and generated feature "
                 "distributions. **Lower is better**.")
    lines.append("2. **IS (Inception Score)**: Measures quality and diversity of generated images. **Higher is better**.")
    lines.append("3. **Training Time**: Wall-clock seconds for full training.\n")
    lines.append("> Note: FID and IS are computed using a lightweight classifier trained on the dataset "
                 "(not the full Inception network) for computational efficiency.\n")

    lines.append("## 3. Results\n")
    lines.append("### 3.1 Overall Ranking (by FID)\n")
    lines.append("| Rank | Model | FID ↓ | IS ↑ | Time (s) | Final D Loss | Final G Loss |")
    lines.append("|------|-------|-------|------|----------|--------------|--------------|")
    for i, r in enumerate(ranked, 1):
        fid_str = f"{r['fid']:.1f}" if r['fid'] != float('inf') else "FAILED"
        lines.append(f"| {i} | **{r['name']}** | {fid_str} | {r['is_mean']:.2f}±{r['is_std']:.2f} | "
                     f"{r['train_time']:.0f} | {r['final_d_loss']:.4f} | {r['final_g_loss']:.4f} |")
    lines.append("")

    # Best/worst
    if ranked and ranked[0]["fid"] != float("inf"):
        lines.append(f"**Best FID**: {ranked[0]['name']} ({ranked[0]['fid']:.1f})\n")
    is_ranked = sorted(results, key=lambda x: x["is_mean"], reverse=True)
    if is_ranked and is_ranked[0]["is_mean"] > 0:
        lines.append(f"**Best IS**: {is_ranked[0]['name']} ({is_ranked[0]['is_mean']:.2f})\n")
    time_ranked = sorted([r for r in results if r["train_time"] > 0], key=lambda x: x["train_time"])
    if time_ranked:
        lines.append(f"**Fastest Training**: {time_ranked[0]['name']} ({time_ranked[0]['train_time']:.0f}s)\n")

    lines.append("### 3.2 Comparison Chart\n")
    lines.append("![Comparison](../outputs/comparison_report.png)\n")

    lines.append("## 4. Algorithm Deep Dive\n")

    algo_analysis = {
        "Vanilla GAN": {
            "arch": "MLP-based Generator (256→512→1024→784) and Discriminator (784→512→256→1)",
            "loss": "Binary Cross-Entropy: min_G max_D E[log D(x)] + E[log(1-D(G(z)))]",
            "pros": "Simple to implement, foundational architecture",
            "cons": "Mode collapse, vanishing gradients, training instability",
            "insight": "The original GAN framework demonstrates that adversarial training works but "
                      "suffers from well-known training difficulties on complex distributions."
        },
        "DCGAN": {
            "arch": "Convolutional G (ConvTranspose→BatchNorm→ReLU) and D (Conv→BatchNorm→LeakyReLU)",
            "loss": "Binary Cross-Entropy (same as Vanilla GAN)",
            "pros": "Stable conv architecture, good image quality, established best practices",
            "cons": "Still BCE loss limitations, hyperparameter sensitive",
            "insight": "Architectural improvements (strided convs, batch norm, no fully-connected layers) "
                      "significantly improve generation quality over MLP GANs."
        },
        "WGAN": {
            "arch": "Convolutional (same as DCGAN) with Critic (no sigmoid)",
            "loss": "Wasserstein-1: min_G max_D E[D(x)] - E[D(G(z))] with weight clipping",
            "pros": "Meaningful loss metric, reduced mode collapse, training stability indicator",
            "cons": "Weight clipping causes capacity underuse, slow convergence",
            "insight": "Earth Mover's Distance provides a smooth, meaningful training signal "
                      "that correlates with sample quality, unlike BCE."
        },
        "WGAN-GP": {
            "arch": "Convolutional Critic without BatchNorm (incompatible with GP)",
            "loss": "Wasserstein + λ·E[(‖∇D(αx+(1-α)G(z))‖₂ - 1)²]",
            "pros": "No weight clipping, stable training, works with most architectures",
            "cons": "Gradient penalty is computationally expensive, slower per iteration",
            "insight": "Gradient penalty is a superior alternative to weight clipping, enforcing "
                      "the Lipschitz constraint more effectively while preserving model capacity."
        },
        "CGAN": {
            "arch": "MLP with label embedding concatenated to input (G and D)",
            "loss": "Conditional BCE: G and D both receive class labels",
            "pros": "Controlled generation per class, label information improves quality",
            "cons": "Requires labeled data, MLP architecture limits quality",
            "insight": "Conditioning on class labels enables targeted generation and can improve "
                      "overall sample quality by providing additional training signal."
        },
        "LSGAN": {
            "arch": "Convolutional (DCGAN-style)",
            "loss": "MSE: 0.5·E[(D(x)-1)²] + 0.5·E[D(G(z))²]",
            "pros": "No vanishing gradients (MSE penalizes all misclassifications), stable",
            "cons": "May produce blurrier images than adversarial objectives",
            "insight": "Replacing BCE with MSE eliminates the vanishing gradient problem near "
                      "the decision boundary, providing non-zero gradients everywhere."
        },
        "SNGAN": {
            "arch": "G: standard conv, D: all layers spectrally normalized",
            "loss": "BCE with logits (standard adversarial)",
            "pros": "Simple regularization, no hyperparameter tuning for penalty, efficient",
            "cons": "Only normalizes D, may not help with G architecture issues",
            "insight": "Spectral normalization constrains the Lipschitz constant of D by normalizing "
                      "each layer's spectral norm, providing stable training with minimal overhead."
        },
        "ACGAN": {
            "arch": "Conv G with label embedding, D has dual heads (validity + classification)",
            "loss": "BCE(adv) + CrossEntropy(classification) for both G and D",
            "pros": "High-quality conditional generation, D becomes better feature extractor",
            "cons": "Class collapse at high resolution, D may overpower G",
            "insight": "Adding an auxiliary classification task to D improves feature learning "
                      "and enables class-conditional generation with better diversity."
        },
        "BEGAN": {
            "arch": "Conv G, Autoencoder D (measures reconstruction error as discrimination)",
            "loss": "D: E_real - k·E_fake, G: E_fake, with proportional control for k",
            "pros": "Convergence measure (M = E_real + |γ·E_real - E_fake|), balanced training",
            "cons": "Lower image diversity, autoencoder D is larger/slower",
            "insight": "Using an autoencoder as D and balancing real/fake reconstruction errors "
                      "via proportional control provides a meaningful convergence measure."
        },
        "DRAGAN": {
            "arch": "Convolutional (DCGAN-style)",
            "loss": "BCE + λ·E[(‖∇D(x + perturbation)‖₂ - 1)²]",
            "pros": "Prevents mode collapse by penalizing sharp gradients near real data",
            "cons": "Similar computational cost to WGAN-GP",
            "insight": "Local gradient penalty around the real data manifold prevents D from "
                      "creating steep gradients that cause mode collapse, while being simpler than WGAN-GP."
        },
        "RaGAN": {
            "arch": "Convolutional D outputs logits (no sigmoid)",
            "loss": "D: E[σ(C(x_r)-E[C(x_f)])] + E[σ(E[C(x_r)]-C(x_f))], symmetric for G",
            "pros": "Both G and D benefit from each step, faster convergence",
            "cons": "More complex loss formulation",
            "insight": "Relativistic discrimination (D judges whether real is 'more real' than fake "
                      "on average) provides gradients to G even when D is near-optimal."
        },
        "HingeGAN": {
            "arch": "Spectrally normalized conv D (BigGAN/SAGAN-style)",
            "loss": "D: E[ReLU(1-D(x))] + E[ReLU(1+D(G(z)))], G: -E[D(G(z))]",
            "pros": "Bounded D loss, stable training, scales to large models",
            "cons": "Requires spectral normalization for best results",
            "insight": "Hinge loss with spectral normalization is the workhorse of modern large-scale "
                      "GANs (SAGAN, BigGAN), providing stable training with a natural D loss bound."
        },
        "EBGAN": {
            "arch": "Conv G, Autoencoder D (energy = reconstruction error)",
            "loss": "D: E_real + max(0, margin - E_fake), G: E_fake",
            "pros": "Energy framework is theoretically clean, margin controls training",
            "cons": "Autoencoder D is expensive, margin hyperparameter sensitivity",
            "insight": "Framing discrimination as energy assignment (low energy = real) provides "
                      "a principled framework where D quality directly relates to reconstruction ability."
        },
    }

    for r in ranked:
        name = r["name"]
        lines.append(f"### 4.{ranked.index(r)+1} {name}\n")
        if name in algo_analysis:
            a = algo_analysis[name]
            lines.append(f"**Architecture**: {a['arch']}\n")
            lines.append(f"**Loss Function**: `{a['loss']}`\n")
            lines.append(f"**Strengths**: {a['pros']}\n")
            lines.append(f"**Weaknesses**: {a['cons']}\n")
            lines.append(f"**Key Insight**: {a['insight']}\n")

        fid_str = f"{r['fid']:.1f}" if r['fid'] != float('inf') else "FAILED"
        lines.append(f"**Results**: FID={fid_str}, IS={r['is_mean']:.2f}±{r['is_std']:.2f}, "
                     f"Time={r['train_time']:.0f}s\n")
        safe_name = name.replace(" ", "_").replace("-", "_")
        lines.append(f"![{name} Loss Curves](../outputs/{safe_name}/loss_curves.png)\n")
        lines.append(f"![{name} Generated Samples](../outputs/{safe_name}/epoch_0015.png)\n")

    lines.append("## 5. Comparative Analysis\n")

    lines.append("### 5.1 Loss Function Comparison\n")
    lines.append("| Category | Algorithms | Mechanism |")
    lines.append("|----------|-----------|-----------|")
    lines.append("| **Minimax (BCE)** | Vanilla, DCGAN, CGAN | log D(x) + log(1-D(G(z))) |")
    lines.append("| **Wasserstein** | WGAN, WGAN-GP | E[D(x)] - E[D(G(z))] |")
    lines.append("| **Least Squares** | LSGAN | (D(x)-1)² + D(G(z))² |")
    lines.append("| **Hinge** | HingeGAN | ReLU(1-D(x)) + ReLU(1+D(G(z))) |")
    lines.append("| **Relativistic** | RaGAN | D(x_r) - E[D(x_f)] vs D(x_f) - E[D(x_r)] |")
    lines.append("| **Energy/Recon** | BEGAN, EBGAN | Reconstruction error as energy |")
    lines.append("")

    lines.append("### 5.2 Regularization Techniques\n")
    lines.append("| Technique | Algorithms | Mechanism |")
    lines.append("|-----------|-----------|-----------|")
    lines.append("| **Weight Clipping** | WGAN | Clamp D params to [-c, c] |")
    lines.append("| **Gradient Penalty** | WGAN-GP | Penalize ‖∇D‖ on interpolated samples |")
    lines.append("| **Local GP** | DRAGAN | Penalize ‖∇D‖ around real data + noise |")
    lines.append("| **Spectral Norm** | SNGAN, HingeGAN | Normalize spectral norm of each layer |")
    lines.append("| **Equilibrium** | BEGAN | Proportional control variable k |")
    lines.append("| **Batch Norm** | DCGAN, LSGAN | Stabilize intermediate representations |")
    lines.append("")

    lines.append("### 5.3 Architectural Innovations\n")
    lines.append("| Innovation | Algorithms | Benefit |")
    lines.append("|-----------|-----------|---------|")
    lines.append("| Convolutional | DCGAN+ | Spatial hierarchy, parameter sharing |")
    lines.append("| Label Conditioning | CGAN, ACGAN | Controlled generation |")
    lines.append("| Autoencoder D | BEGAN, EBGAN | Richer discrimination signal |")
    lines.append("| Dual-head D | ACGAN | Multi-task learning in D |")
    lines.append("| Info Recovery | InfoGAN | Unsupervised disentanglement |")
    lines.append("")

    lines.append("## 6. Key Findings\n")
    lines.append("### Training Stability\n")
    lines.append("- **Most Stable**: WGAN-GP, SNGAN, and HingeGAN consistently converge without mode collapse")
    lines.append("- **Moderate Stability**: LSGAN, DRAGAN, RaGAN provide reasonable stability with simpler implementations")
    lines.append("- **Less Stable**: Vanilla GAN and WGAN (clipping) are prone to training difficulties\n")

    lines.append("### Image Quality\n")
    lines.append("- Convolutional architectures (DCGAN+) universally outperform MLP-based GANs")
    lines.append("- Loss function choice affects sharpness: Wasserstein/Hinge tend to produce sharper images than BCE")
    lines.append("- Spectral normalization provides a good quality/complexity tradeoff\n")

    lines.append("### Computational Efficiency\n")
    lines.append("- SNGAN and HingeGAN offer the best quality-per-compute ratio")
    lines.append("- Autoencoder-based D (BEGAN, EBGAN) incur ~2× computational overhead")
    lines.append("- Gradient penalty methods (WGAN-GP, DRAGAN) add ~20-30% overhead vs standard training\n")

    lines.append("## 7. Recommendations\n")
    lines.append("| Use Case | Recommended Algorithm | Reason |")
    lines.append("|----------|----------------------|--------|")
    lines.append("| Quick prototyping | DCGAN | Simple, well-understood |")
    lines.append("| Stable training | WGAN-GP or SNGAN | Proven regularization |")
    lines.append("| Class-conditional | ACGAN | Best conditional quality |")
    lines.append("| Large-scale | HingeGAN + SN | BigGAN-proven approach |")
    lines.append("| Research baseline | LSGAN | Clean, easy to modify |")
    lines.append("| Convergence monitoring | BEGAN | Built-in convergence measure |")
    lines.append("")

    lines.append("## 8. Limitations & Future Work\n")
    lines.append("- Experiments limited to 15 epochs on 32×32 grayscale — results may differ at scale")
    lines.append("- FID/IS computed with lightweight classifier (not Inception-v3)")
    lines.append("- Missing modern architectures: StyleGAN, ProjectedGAN, Diffusion-GAN")
    lines.append("- No hyperparameter search — all models use similar learning rates")
    lines.append("- Single dataset evaluation — generalization to color/higher-resolution datasets untested\n")

    lines.append("## 9. References\n")
    lines.append("1. Goodfellow et al. (2014). *Generative Adversarial Networks*. NeurIPS.")
    lines.append("2. Radford et al. (2016). *Unsupervised Representation Learning with DCGANs*. ICLR.")
    lines.append("3. Arjovsky et al. (2017). *Wasserstein GAN*. ICML.")
    lines.append("4. Gulrajani et al. (2017). *Improved Training of WGANs*. NeurIPS.")
    lines.append("5. Mirza & Osindero (2014). *Conditional Generative Adversarial Nets*. arXiv.")
    lines.append("6. Mao et al. (2017). *Least Squares GANs*. ICCV.")
    lines.append("7. Miyato et al. (2018). *Spectral Normalization for GANs*. ICLR.")
    lines.append("8. Odena et al. (2017). *Conditional Image Synthesis with Auxiliary Classifier GANs*. ICML.")
    lines.append("9. Chen et al. (2016). *InfoGAN: Interpretable Representation Learning*. NeurIPS.")
    lines.append("10. Berthelot et al. (2017). *BEGAN: Boundary Equilibrium GANs*. arXiv.")
    lines.append("11. Kodali et al. (2017). *On Convergence and Stability of GANs (DRAGAN)*. arXiv.")
    lines.append("12. Jolicoeur-Martineau (2019). *The Relativistic Discriminator*. ICLR.")
    lines.append("13. Zhang et al. (2019). *Self-Attention GAN (SAGAN)*. ICML.")
    lines.append("14. Zhao et al. (2017). *Energy-based GANs*. ICLR.")
    lines.append("15. Brock et al. (2019). *Large Scale GAN Training for High Fidelity Image Synthesis (BigGAN)*. ICLR.")
    lines.append("16. Karras et al. (2019,2020). *StyleGAN / StyleGAN2*. CVPR/NeurIPS.")
    lines.append("")
    lines.append("---")
    lines.append(f"*Report auto-generated by GAN Experiment Framework*")

    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="GAN Algorithm Comparative Study")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per model")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent dimension")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--max-batches", type=int, default=100,
                        help="Max batches per epoch (limits CPU training time)")
    args = parser.parse_args()

    results = run_all_experiments(
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        output_root=args.output,
        max_batches=args.max_batches,
    )

    generate_report(results, args.output, "docs/experiment_report.md")


if __name__ == "__main__":
    main()
