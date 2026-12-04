# VisionGuard

### Industrial Visual Anomaly Detection and Robustness Evaluation System

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Anomalib](https://img.shields.io/badge/Anomalib-2.7.1-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Status](https://img.shields.io/badge/Status-Local%20Demo%20Ready-success)

## 1. Project Overview

VisionGuard is a computer vision-based industrial visual anomaly
detection system that identifies defective products and localizes
anomalous regions through spatial anomaly maps.

The project comparatively evaluates vision-language and memory-based
anomaly detection approaches under clean and corrupted image
conditions using the MVTec AD benchmark.

It investigates detection performance, localization quality,
reference data efficiency, computational requirements and robustness
against image corruptions.

## 2. Problem Statement

Traditional supervised industrial defect detection systems often
require large quantities of labeled defective samples.

However, industrial defects can be rare, unpredictable and expensive
to annotate.

VisionGuard investigates alternative anomaly detection approaches
that reduce the dependence on labeled defective training images.

## 3. Key Features

- Zero-shot visual anomaly detection using WinCLIP.
- Few-shot detection with 1, 2, 3, 4 and 8 normal reference images.
- Memory-based anomaly detection using PatchCore.
- Evaluation across 15 industrial product categories.
- Robustness evaluation under four image corruption types.
- Image-level and pixel-level performance evaluation.
- Runtime and GPU memory analysis.
- Spatial anomaly heatmaps and defect segmentation masks.
- Side-by-side qualitative model comparison.
- Interactive six-page Streamlit application.
- Reusable inference pipeline with on-demand model initialization.

## 4. Models

### WinCLIP

WinCLIP uses pretrained vision-language representations to perform
zero-shot and few-shot visual anomaly detection.

Evaluated reference configurations:

- 0-shot
- 1-shot
- 2-shot
- 3-shot
- 4-shot
- 8-shot

### PatchCore

PatchCore extracts patch-level features from a pretrained CNN and
constructs a memory bank of normal image representations.

Anomaly scores are generated using distances between test image
features and normal reference features.

Configuration:

- Backbone: Wide ResNet-50-2
- Feature layers: layer2 and layer3
- Coreset sampling ratio: 0.1

## 5. Dataset

The project uses the MVTec Anomaly Detection dataset.

The dataset contains 15 categories:

| Object Categories | Texture Categories |
|---|---|
| Bottle | Carpet |
| Cable | Grid |
| Capsule | Leather |
| Hazelnut | Tile |
| Metal Nut | Wood |
| Pill | |
| Screw | |
| Toothbrush | |
| Transistor | |
| Zipper | |

Dataset:
https://www.mvtec.com/company/research/datasets/mvtec-ad

The original dataset is not included in this repository.

## 6. Experimental Methodology

- Fixed experimental random seed: 42.
- Independent validation and test subsets.
- Validation split ratio: 0.3.
- Validation-based threshold calibration.
- Consistent category-level experimental configurations.
- Fixed clean calibration during robustness evaluation.
- Category-level macro-average performance comparison.

### Experimental Scope

| Experiment | Evaluation Records |
|---|---:|
| WinCLIP clean-image benchmark | 90 |
| PatchCore clean-image benchmark | 15 |
| Robustness evaluation | 312 |
| Total | 417 |

The robustness records include 24 repeated clean controls.

## 7. Evaluation Metrics

- Image-level AUROC
- Image-level F1 Score
- Pixel-level AUROC
- Pixel-level F1 Score
- Model setup and evaluation runtime
- Peak allocated GPU memory

## 8. Robustness Evaluation

Four corruption types were evaluated at three severity levels.

| Corruption | Mild | Moderate | Severe |
|---|---:|---:|---:|
| Gaussian Blur (sigma) | 0.5 | 1.5 | 3.0 |
| Gaussian Noise (std) | 0.02 | 0.05 | 0.10 |
| Brightness Factor | 0.8 | 0.6 | 0.4 |
| JPEG Quality | 70 | 40 | 15 |

Robustness categories:

- Bottle
- Capsule
- Metal Nut
- Carpet
- Leather
- Tile

Evaluated configurations:

- WinCLIP 0-shot
- WinCLIP 1-shot
- WinCLIP 8-shot
- PatchCore

Corruptions are applied during evaluation without storing separate
corrupted copies of the dataset.

## 9. Experimental Results

### Clean-Image Performance

The following values represent category-level macro averages
expressed as percentages.

| Model | Image AUROC | Image F1 | Pixel AUROC | Pixel F1 |
|---|---:|---:|---:|---:|
| WinCLIP 0-shot | 90.23 | 89.60 | 82.27 | 22.94 |
| WinCLIP 1-shot | 90.66 | 89.85 | 90.79 | 35.83 |
| WinCLIP 2-shot | 91.86 | 90.61 | 91.09 | 36.23 |
| WinCLIP 3-shot | 92.96 | 90.78 | 91.33 | 37.31 |
| WinCLIP 4-shot | 92.70 | 91.21 | 91.35 | 37.55 |
| WinCLIP 8-shot | 93.82 | 91.17 | 91.78 | 39.05 |
| PatchCore | 98.55 | 95.12 | 98.13 | 55.45 |

### Key Findings

- PatchCore achieved the highest overall clean-image performance.
- Few-shot WinCLIP substantially improved pixel-level localization
  compared with zero-shot WinCLIP.
- WinCLIP demonstrated competitive detection performance using
  limited normal reference images.
- PatchCore achieved the strongest average performance across
  corrupted conditions.
- WinCLIP demonstrated higher mean image AUROC than PatchCore
  under severe JPEG compression in the evaluated robustness subset.
- Brightness reduction affected WinCLIP's threshold-based
  classification performance.

## 10. System Architecture

```text
Input Product Image
        |
Image Preprocessing
        |
WinCLIP / PatchCore
        |
Feature-Based Anomaly Detection
        |
Anomaly Score and Spatial Anomaly Map
        |
Validation-Calibrated Postprocessing
        |
Normal / Defective Prediction
        |
Heatmap Overlay and Segmentation Mask
        |
Streamlit Application
```

## 11. Streamlit Application

The application contains six interactive pages:

1. Home
2. Defect Detection
3. Model Analytics
4. Robustness Analysis
5. Model Comparison
6. About Project

The live inference module supports:

- Product category selection.
- Model selection.
- Custom image uploads.
- Dataset sample selection.
- Normal or defective prediction.
- Anomaly score visualization.
- Adjustable heatmap opacity.
- Defect mask generation.
- Downloadable heatmap overlays.
- Model reuse and GPU memory release.

## 12. Project Structure

```text
VisionGuard/
├── app/
│   ├── app.py
│   └── styles.css
├── src/
│   ├── corruptions.py
│   ├── robustness_evaluation.py
│   ├── anomaly_visualization.py
│   ├── compare_visualizations.py
│   ├── inference.py
│   └── test_inference.py
├── experiments/
├── notebooks/
├── results/
├── requirements.txt
├── requirements-full.txt
├── environment.yml
├── environment-history.yml
├── .gitignore
└── README.md
```

Additional benchmark scripts and experimental artifacts are
available in their respective project directories.

Dataset files, model weights and selected generated visualizations
are excluded from version control.

## 13. Technology Stack

- Python
- PyTorch
- Torchvision
- PyTorch Lightning
- Anomalib
- OpenCLIP
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Git and GitHub

## 14. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/KhandelwalNeev/VisionGuard.git
cd VisionGuard
```

Repository access is required if the repository is private.

### Create a Conda Environment

```bash
conda create -n VisionGuard python=3.12 -y
conda activate VisionGuard
```

### Install PyTorch

The original experimental environment used:

- PyTorch 2.14.1+cu126
- Torchvision 0.29.1+cu126

Install compatible CUDA-enabled PyTorch and Torchvision builds
using the official installation instructions:

https://pytorch.org/get-started/locally/

### Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Dataset Setup

Download and extract MVTec AD into:

```text
data/MVTecAD/
```

Each category should contain its corresponding train, test
and ground_truth directories.

### Launch Application

```bash
python -m streamlit run app/app.py
```

Open:

http://localhost:8501

The current live inference implementation requires a CUDA-enabled
GPU and local category-specific dataset files.

The model comparison page requires locally generated qualitative
visualization artifacts.

## 15. Experimental Hardware

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU
- GPU Memory: 6 GB
- System Memory: 16 GB
- Operating System: Windows 11
- Environment Manager: Anaconda
- Development Environment: Visual Studio Code

## 16. Limitations

- Experiments are limited to the MVTec AD benchmark.
- Robustness evaluation covers six product categories.
- Experiments use a single random seed.
- Qualitative localization comparisons cover the Bottle category.
- Live inference requires category-specific preparation and calibration.
- Zero-shot WinCLIP evaluation still uses validation-based calibration.
- The current application requires CUDA-enabled hardware.
- Normalized anomaly scores are not calibrated defect probabilities.
- Results may not generalize directly to real industrial environments.
- Existing pretrained architectures are used rather than proposing
  a novel neural network architecture.

## 17. Future Scope

- Evaluation on additional industrial anomaly detection datasets.
- Multi-seed experiments and statistical significance analysis.
- CPU-compatible inference and model optimization.
- Persistent model and memory bank storage.
- Real-time industrial camera integration.
- Cloud-based GPU deployment.
- Automated industrial quality inspection pipelines.

## 18. Research References

1. WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation.
   https://arxiv.org/abs/2303.14814

2. Towards Total Recall in Industrial Anomaly Detection (PatchCore).
   https://arxiv.org/abs/2106.08265

3. Learning Transferable Visual Models From Natural Language
   Supervision (CLIP).
   https://arxiv.org/abs/2103.00020

4. MVTec Anomaly Detection Dataset.
   https://www.mvtec.com/company/research/datasets/mvtec-ad

5. Anomalib Documentation.
   https://anomalib.readthedocs.io/

## 19. Author

**Neev Khandelwal**

B.Tech Computer Science and Engineering
Specialization in Artificial Intelligence and Machine Learning

JECRC University

GitHub: https://github.com/KhandelwalNeev

## 20. Project Status

Core development, experimental benchmarking, statistical analysis,
qualitative visualization and local application testing are complete.

VisionGuard is an academic research and engineering prototype
developed as a major project.
