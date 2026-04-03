# GANdiscremin

Comprehensive collection of Generative Adversarial Network (GAN) implementations,
training utilities, notebooks, and experimental results used for a comparative
study of GAN algorithms on Fashion-MNIST and CIFAR-10.

Table of Contents
-----------------

- [Project Overview](#project-overview)
- [Highlights](#highlights)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Data](#data)
- [Quickstart](#quickstart)
- [Running Experiments](#running-experiments)
- [Training & Evaluation](#training--evaluation)
- [Model Zoo & Examples](#model-zoo--examples)
- [Notebooks](#notebooks)
- [Outputs](#outputs)
- [Contributing](#contributing)
- [License](#license)

Project Overview
----------------

`GANdiscremin` is an educational and research-oriented codebase that implements
multiple GAN variants (Vanilla, DCGAN, WGAN, WGAN-GP, CGAN, ACGAN, LSGAN,
SNGAN, BEGAN, DRAGAN, RaGAN, HingeGAN, EBGAN, InfoGAN, etc.) and evaluates them
under a single experimental framework. The goal is to provide a reproducible
benchmark for understanding the behavior of different GAN objectives and
regularization techniques.

Highlights
----------

- Implements a wide set of GAN variants in `src/models/`.
- Single entrypoint for experiments: `00_main.py`.
- Data utilities and preprocessing in `src/utils/data_loader.py`.
- Lightweight evaluation (FID/IS variants) and visualization utilities.
- Notebooks for ad-hoc experiments and model inspection.

Repository Structure
--------------------

- [00_main.py](00_main.py) - Main entrypoint that runs the full experimental suite.
- [248-cifar_GAN.py](248-cifar_GAN.py) - Single-file CIFAR example (legacy).
- [requirements.txt](requirements.txt) - Python dependencies.
- [scripts/run_experiments.sh](scripts/run_experiments.sh) - Helper script to run experiments.
- [src/](src/) - Source code.
	- [src/experiment_runner.py](src/experiment_runner.py) - Orchestrates experiments.
	- [src/models/](src/models/) - Implementations of GAN variants (e.g., `dcgan.py`).
	- [src/utils/](src/utils/) - Data loading, metrics, and visualization helpers.
- [data/](data/) - Datasets or download targets (Fashion-MNIST, CIFAR-10).
- [notebooks/]() - Interactive experiments and demos (various .ipynb files at repo root).
- [outputs/](outputs/) - Saved models, generated samples, and result summaries.
- [docs/](docs/) - Generated experiment reports and supporting documentation.

Requirements
------------

- Python 3.8+ recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

- If you plan to use CUDA, install a PyTorch build with CUDA support (see
	https://pytorch.org/) and ensure the GPU drivers are correctly installed.

Data
----

The experiments use standard datasets (Fashion-MNIST and CIFAR-10). Data
utilities in `src/utils/data_loader.py` can download and prepare datasets for
training. By default datasets are stored under the `data/` directory.

Example: the project contains helper functions `get_fashion_mnist`,
`get_mnist`, and `get_cifar10` in `src/utils/data_loader.py` which automatically
download the data and return a PyTorch `DataLoader` ready for training.

Quickstart
----------

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the full experimental suite (defaults: 15 epochs, batch size 64):

```bash
bash scripts/run_experiments.sh
```

Or run a single experiment via the main entrypoint:

```bash
python 00_main.py --epochs 15 --batch-size 64
```

Running Experiments
-------------------

`00_main.py` provides CLI options to control the experiments. Key flags:

- `--epochs` : training epochs per model (default: 15)
- `--batch-size` : batch size (default: 64)
- `--latent-dim` : latent vector size (default: 100)
- `--output` : output directory (default: `outputs`)
- `--max-batches` : optional limit on batches per epoch for faster tests

The script will save model checkpoints, generated images, loss curves, and a
summary JSON into `outputs/` and will auto-generate a markdown report in
`docs/experiment_report.md`.

Training & Evaluation
---------------------

- Training code is implemented in `src/experiment_runner.py` which imports model
	implementations from `src/models/` and uses the data loaders in
	`src/utils/data_loader.py`.
- Evaluation metrics (FID/IS approximations and runtime statistics) are in
	`src/utils/metrics.py`.
- Visualizations and sample grid saving are in `src/utils/visualization.py`.

Model Zoo & Examples
--------------------

Example: Load a trained DCGAN generator and sample images (CPU example):

```python
import torch
from src.models.dcgan import Generator
from torchvision.utils import save_image

# Instantiate model (match training config)
G = Generator(latent_dim=100, channels=1, img_size=32)
# Load saved weights (state dict)
G.load_state_dict(torch.load('outputs/DCGAN/generator.pth', map_location='cpu'))
G.eval()

with torch.no_grad():
		z = torch.randn(16, 100)
		samples = G(z)
		# Convert from [-1,1] to [0,1] and save a grid
		save_image((samples + 1) / 2, 'sample_grid.png', nrow=4)
```

If `torch.load` fails due to a different saving convention, inspect the file
content or the model training script that produced the checkpoint.

Notebooks
---------

Several notebooks are provided for interactive experiments and model
visualization, including:

- `cGAN_model.ipynb`
- `mp_gan2.ipynb`
- `pix2pix-gan-to-generate-maps-from-satellite-images.ipynb`

Open them with Jupyter or VS Code's notebook viewer to run experiments
interactively.

Outputs
-------

The `outputs/` directory contains subfolders per algorithm (e.g., `DCGAN/`)
with saved generator/discriminator checkpoints, sample images per epoch, loss
curves, and a `results.json` with aggregated metrics.

Contributing
------------

Contributions are welcome. Recommended workflow:

1. Fork the repository and create a feature branch.
2. Add a new model under `src/models/` and register it in
	 `src/experiment_runner.py`.
3. Add tests or a small notebook demonstrating expected behavior.
4. Open a pull request describing the model and what it adds to the study.

Please follow existing coding style (PEP8) and keep changes focused and
documented.

License
-------

This repository does not include a license file by default. Add a LICENSE file
if you intend to publish or redistribute the code. For internal research use,
please follow your institution's policies regarding code sharing.

Contact
-------

For questions or help running experiments, open an issue or contact the
repository owner.
