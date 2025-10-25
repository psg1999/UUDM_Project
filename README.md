# UUDM: Universal Urban Downscaling Model

A hierarchical meta-learning framework for disaggregating district-level urban data to sub-district level using MAML and U-Net architectures.

![Graphical Abstract](Graphical_Abstract.png)

## Overview

**UUDM (Universal Urban Downscaling Model)** addresses spatial data disaggregation in urban systems through a hierarchical meta-learning approach. The model learns transferable downscaling patterns from Seoul's administrative hierarchy (25 districts → 422 sub-districts) and can adapt to new urban indicators with minimal training data.

### Key Features
- **Hierarchical Decomposition**: Seoul → Region (5) → District (25) → Sub-district (422)
- **Meta-Learning**: Fast adaptation to new statistical tasks via MAML
- **Spatial Integration**: U-Net encoder for 91 land use image channels
- **Multi-GPU Support**: Distributed training on 4× NVIDIA A6000 GPUs

## Project Structure

```
UUDM_project/
├── upload/
│   ├── district_stat.geojson        # District-level GeoJSON data
│   └── subdistrict_stat.geojson     # Sub-district-level GeoJSON data
├── land_use_image/                  # 64×64 microscopic land use images (91 channels)
├── model/
│   ├── uudm.py                      # Full UUDM (Meta-Learning + U-Net)
│   ├── metalearning.py              # Meta-Learning only (ablation)
│   ├── DLbased.py                   # U-Net baseline
│   ├── MLbased.py                   # Random Forest, SVM
│   ├── statistical.py               # Spatial Regression, Kriging
│   └── rulebased.py                 # Uniform, Population-weighted
├── requirements.txt
├── Graphical_Abstract.png
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.9+
- CUDA 11.0+ with cuDNN
- 4× NVIDIA A6000 GPUs (or similar)

### Installation

```bash
git clone https://github.com/psg1999/UUDM_Project.git
cd UUDM_Project
pip install -r requirements.txt
```

### Data Setup

Place files in appropriate directories:
- `upload/district_stat.geojson` - 25 districts with 518 statistical indicators
- `upload/subdistrict_stat.geojson` - 422 sub-districts with 518 indicators
- `land_use_image/*.png` - 422 images (64×64, 91 channels each)

## Usage

### Training UUDM (Multi-GPU)

```bash
cd model
torchrun --nproc_per_node=4 uudm.py
```

### Running Baselines

```bash
cd model
python rulebased.py      # Uniform, Population-weighted
python statistical.py    # Spatial Regression, Kriging
python MLbased.py        # Random Forest, SVM
python DLbased.py        # U-Net
python metalearning.py   # Meta-Learning only
```

## Methodology

### UUDM Architecture

**Three-Level Hierarchy:**

1. **Level 1: Seoul → Region**
   - U-Net encoder processes 91 land use images
   - Learns importance weights for each land use type
   - Distributes to 5 regions

2. **Level 2: Region → District**
   - Region-specific distribution networks
   - Spatial heatmap encoding
   - Outputs 25 district values

3. **Level 3: District → Sub-district**
   - Pattern matching with microscopic images
   - Constraint enforcement (Sub-district sums = District value)
   - Outputs 422 sub-district values

**Meta-Learning (MAML):**
- Inner loops: 3 steps per level for task adaptation
- Outer loop: Meta-optimization across 518 statistical tasks
- Support/Query split: 80/20 for each task

### Baseline Methods

**Nine baselines across five categories:**

**(a) Rule-Based:**
- Uniform Distribution
- Population-Weighted Distribution

**(b) Statistical:**
- Spatial Regression (Ridge)
- Kriging (RBF interpolation)

**(c) Machine Learning:**
- Random Forest (100 trees)
- Support Vector Machine (RBF kernel)

**(d) Deep Learning:**
- U-Net (5-level encoder-decoder)

**(e) Ablation:**
- Meta-Learning without U-Net

## Model Configuration

### UUDM Parameters
- **Inner LR**: 0.01 (learnable per level)
- **Meta LR**: 0.001
- **Meta-Batch Size**: 16 tasks
- **Inner Steps**: [3, 3, 3]
- **Loss Weights**: [0.3, 0.3, 0.4] for three levels

### Training Setup
- **GPUs**: 4× NVIDIA A6000 (48GB)
- **Batch Size**: 64 (16 per GPU)
- **Cross-Validation**: 5-fold
- **Optimizer**: Adam with weight decay 1e-5
- **Early Stopping**: Patience 20 epochs

### DDP Configuration
- **Backend**: NCCL
- **Find Unused Parameters**: True (for MAML)
- **Gradient Clipping**: Max norm 1.0

## Evaluation

**Metrics:**
- R² Score (Coefficient of Determination)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)

**Protocol:**
- 5-fold cross-validation
- Per-task evaluation (518 statistical indicators)
- Averaged across folds

---

**Version**: 1.0.0  
**Last Updated**: October 2024  
**Hardware**: 4× NVIDIA A6000 GPUs  
**Framework**: PyTorch + DDP