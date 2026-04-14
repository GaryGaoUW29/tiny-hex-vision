# EMNIST Hexadecimal Recognition for FPGA

This repository contains a lightweight Convolutional Neural Network (CNN) designed up to recognize handwritten hexadecimal characters (0-9, A-F, a-f).

It serves as the **software algorithm baseline and training pipeline** for a future hardware deployment targeting an FPGA based edge-vision system.

## Project Scope
This project is an isolated software milestone. The overarching goal is to implement a 1-bit camera inference engine purely on FPGA fabric. 

This repository solves the algorithmic prerequisites:
1. **Data Curation**: Extracts only hex-relevant classes (16 targets) from the massive EMNIST dataset.
2. **Hardware Constraint Modeling**: Forces 1-bit thresholding (binarization) during the PyTorch data-pipeline to perfectly emulate binary output from a 1-bit FPGA camera sensor.
3. **Resource-Bounded CNN**: Implements a highly distilled CNN architecture (`HexCNN`) mathematically small enough to eventually fit onto constrained FPGA BRAM and DSP slices.

## Key Features
*   **Custom Binarization Transform**: Guarantees weights are learned exclusively for pure black & white topologies.
*   **Label Remapping Module**: Intelligently maps lowercase letters (a-f) to their uppercase (A-F) target buckets, boosting training resilience for uncontrolled handwriting without expanding final classification width beyond 16 nodes.
*   **Two Evaluation Paths**: Ships with both a strict uppercase-only variant and a mixed-case variant for robustness validation.

## Repository Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision matplotlib
```

## Execution Flow
1. `dataset_builder_mixed.py` — Fetches EMNIST, slices hex categories, and packs optimized `.pt` subsets.
2. `train_mixed.py` — Trains the lightweight CNN for 8 epochs on the unified dataset.
3. `evaluate_mixed.py` — Runs a massive inference test on the withheld validation set.
4. `show_errors_mixed.py` — Visualizes a 4x10 grid of successes and failures.

## Next Steps
- Translate PyTorch floating-point tensors into fixed-point integers (Quantization).
- Export mathematical weights for Verilog / SystemVerilog state machines.
- Transition inference to real-time image buffering loops.