# GANdiscremin

Comprehensive collection of Generative Adversarial Network (GAN) implementations,
training utilities, notebooks, and experimental results used for a comparative
study of GAN algorithms on Fashion-MNIST and CIFAR-10.

Table of Contents
-----------------

- [Project Overview](#project-overview)
- [Highlights](#highlights)
- [Repository Structure](#repository-structure)
- [Results](#results)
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

Results
-------

All 13 models on Fashion-MNIST, 15 epochs of 400 batches (64 pictures each),
one training run per model, on one RTX 3050 laptop:

```bash
python 00_main.py --epochs 15 --max-batches 400
```

| Model | Distance (lower is better) | Three measurements | Inception score | Training |
| --- | --- | --- | --- | --- |
| ACGAN | 0.070 | 0.068 to 0.071 | 5.04 | 274 s |
| LSGAN | 0.074 | 0.071 to 0.080 | 4.65 | 271 s |
| SNGAN | 0.091 | 0.091 to 0.092 | 5.02 | 279 s |
| DRAGAN | 0.118 | 0.113 to 0.122 | 4.44 | 334 s |
| DCGAN | 0.139 | 0.131 to 0.146 | 4.59 | 259 s |
| WGAN-GP | 0.151 | 0.141 to 0.163 | 4.67 | 223 s |
| RaGAN | 0.156 | 0.149 to 0.161 | 4.67 | 280 s |
| HingeGAN | 0.197 | 0.179 to 0.200 | 5.21 | 282 s |
| CGAN | 0.471 | 0.466 to 0.473 | 5.73 | 120 s |
| Vanilla GAN | 0.504 | 0.503 to 0.574 | 4.73 | 118 s |
| WGAN | 0.940 | 0.934 to 0.985 | 3.54 | 166 s |
| EBGAN | 1.946 | 1.921 to 1.992 | 2.40 | 339 s |
| BEGAN | 4.074 | 4.040 to 4.106 | 1.52 | 337 s |

Real pictures against other real pictures get 0.004 to 0.010. This is the
floor: no model can be better.

![Real pictures and samples of all 13 models](docs/samples.png)

How to read the table:

- Every model was trained once. The three measurements repeat only the scoring,
  so small gaps (ACGAN and LSGAN, for example) do not show which model is better.
- The distance is a Frechet distance on 128 averaged features of a small
  classifier trained on this dataset, with 10,000 generated pictures. It cannot
  be compared with FID values from papers, which use Inception-v3.
- The raw numbers are in [docs/scores.json](docs/scores.json).

Two faults in the earlier scores were repaired:

1. The distance used 256 pictures for 2,048 features. With so few pictures it is
   mostly error: real pictures scored 178 against other real pictures, and DCGAN
   scored 198. The code now refuses too few pictures and also reports the floor.
2. CGAN and ACGAN were scored on class 0 only and compared with real pictures of
   all ten classes. With random classes, ACGAN went from 0.767 to 0.070 and CGAN from
   3.516 to 0.471.

The `results.json` files in `outputs/` come from the earlier scoring and should
not be used.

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

The code written for this repository is under the MIT License, see [LICENSE](LICENSE).
The notebook `pix2pix-gan-to-generate-maps-from-satellite-images.ipynb` and the datasets
may come from other authors. They keep their own terms and are not covered by it.

Contact
-------

For questions or help running experiments, open an issue or contact the
repository owner.
