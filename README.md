# Steganalysis Security Evaluation Toolkit

A deep learning-based steganalysis framework for evaluating the security of steganography methods. Implements three state-of-the-art CNN-based detectors: **YeNet**, **XuNet**, and **SRNet**.

## Overview

This toolkit evaluates how well a steganography method resists detection using the metric **P(Stego)** - probability that an image contains hidden data:

| P(Stego)  | Interpretation                                 |
| --------- | ---------------------------------------------- |
| **≈ 50%** | Ideal - detector cannot distinguish from cover |
| **< 45%** | Classified as COVER (clean)                    |
| **> 55%** | Classified as STEGO (contains hidden data)     |

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Demo with Example Images

```bash
# Test cover (clean) image - should show P(Stego) ≈ 3%
python test_single_image.py examples/cover_example.png

# Test stego image - should show P(Stego) ≈ 100%
python test_single_image.py examples/stego_example.png
```

### Test a Single Image

```bash
python test_single_image.py <image_path>
```

### Test Multiple Images

```bash
for f in *.png; do python test_single_image.py "$f"; done
```

### Example Output

```
Testing: image.png
======================================================================
Model      P(Stego)     Interpretation  Note
----------------------------------------------------------------------
YeNet        9.60%      COVER           Likely clean/original
XuNet        0.00%      COVER           Likely clean/original
SRNet        0.00%      COVER           Likely clean/original
----------------------------------------------------------------------
AVERAGE      3.20%      COVER
======================================================================
VERDICT: High probability of COVER (3.2% < 50%)
```

## Models

### YeNet

Ye, J., Ni, J., & Yi, Y. (2017). _Deep Learning Hierarchical Representations for Image Steganalysis_. IEEE TIFS.

**DOI**: [10.1109/TIFS.2017.2710946](https://doi.org/10.1109/TIFS.2017.2710946)

| Parameter     | Value    |
| ------------- | -------- |
| Optimizer     | Adadelta |
| Learning Rate | 0.4      |
| Epochs        | 100      |

### XuNet

Xu, G., Wu, H. Z., & Shi, Y. Q. (2016). _Structural Design of CNNs for Steganalysis_. IEEE SPL.

**DOI**: [10.1109/LSP.2016.2548421](https://doi.org/10.1109/LSP.2016.2548421)

| Parameter     | Value  |
| ------------- | ------ |
| Optimizer     | Adam   |
| Learning Rate | 5×10⁻⁴ |
| Epochs        | 200    |

### SRNet

Boroumand, M., Chen, M., & Fridrich, J. (2019). _Deep Residual Network for Steganalysis_. IEEE TIFS.

**DOI**: [10.1109/TIFS.2018.2871749](https://doi.org/10.1109/TIFS.2018.2871749)

| Parameter     | Value  |
| ------------- | ------ |
| Optimizer     | Adamax |
| Learning Rate | 1×10⁻³ |
| Epochs        | 200    |

## Dataset

Models trained on **BOSSbase 1.01** with **S-UNIWARD 0.4 bpp** stego images.

| Dataset       | Download                                                                 |
| ------------- | ------------------------------------------------------------------------ |
| BOSSbase 1.01 | [Download](http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip) |
| BOWS2 (Alt)   | [Download](http://dde.binghamton.edu/download/ImageDB/BOWS2_OrigEp3.tgz) |

## Project Structure

```
├── test_single_image.py    # Testing script
├── yenet.py                # YeNet training
├── xunet.py                # XuNet training
├── srnet.py                # SRNet training
├── config.py               # Hyperparameters
├── prepare_and_train.sh    # Training pipeline
├── examples/               # Demo images (cover & stego)
├── models/                 # Model architectures
├── checkpoints/            # Trained weights (best_model.pt)
├── utils/                  # Utilities
└── scripts/                # Data preparation
```

## Training

### 1. Prepare Dataset

```bash
# Download and extract BOSSbase
wget http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
unzip BOSSbase_1.01.zip -d data/raw/

# Resize to 256×256
python scripts/resize_images.py --input data/raw/BOSSbase_1.01 --output data/processed

# Generate stego images
python scripts/generate_stego.py --input data/processed --output data/stego --payload 0.4

# Split dataset (70/15/15)
python scripts/split_dataset.py --cover data/processed --stego data/stego --output data
```

### 2. Train Models

```bash
python yenet.py   # ~3-4 hours
python xunet.py   # ~5-6 hours
python srnet.py   # ~8-10 hours
```

## Citation

```bibtex
@article{ye2017deep,
  title={Deep Learning Hierarchical Representations for Image Steganalysis},
  author={Ye, Jian and Ni, Jiangqun and Yi, Yang},
  journal={IEEE TIFS},
  year={2017}
}

@article{xu2016structural,
  title={Structural Design of CNNs for Steganalysis},
  author={Xu, Guanshuo and Wu, Han-Zhou and Shi, Yun Q},
  journal={IEEE SPL},
  year={2016}
}

@article{boroumand2019deep,
  title={Deep Residual Network for Steganalysis of Digital Images},
  author={Boroumand, Mehdi and Chen, Mo and Fridrich, Jessica},
  journal={IEEE TIFS},
  year={2019}
}
```

## License

For academic research purposes only.

## Acknowledgments

- [Deep-Steganalysis](https://github.com/albblgb/Deep-Steganalysis) - Model implementations
- BOSSbase dataset - Binghamton University DDE Lab
