#!/bin/bash
# Run all GAN experiments
set -e
cd "$(dirname "$0")/.."

echo "=== GAN Algorithm Comparative Study ==="
echo "Installing dependencies..."
pip install -q -r requirements.txt

echo "Running experiments..."
python 00_main.py --epochs 15 --batch-size 64

echo "=== Done! Check outputs/ and docs/experiment_report.md ==="
