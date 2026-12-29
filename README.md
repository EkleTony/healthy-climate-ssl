# GeoModRank: Self-Supervised Spatial Embeddings for Multimodal Geospatial Data

This repository implements a spatially-aware self-supervised learning framework for synthetic geospatial data. It combines spatial graph structure with multimodal masked reconstruction to learn region-level representations, with fixed seeds for reproducibility.

An earlier version was developed for a postdoctoral research evaluation in AI for climate adaptation.

## Paper and Extended Study

**GeoModRank: A Controlled Study of Self-Supervised Spatial Embeddings for Multimodal Geospatial Interpolation**
Ocheme Anthony Ekle, 2026. arXiv link coming soon.

The paper extends the original report from one dataset to 20 and adds feature-aware baselines, an untrained encoder, ablations, and spatially blocked splits.

**Main result:** GeoModRank beats IDW, kNN, and Nadaraya-Watson regression on coordinates, but a ridge regressor on neighborhood-averaged features matches it on random splits and outperforms it on blocked splits.

Code and saved results are in [`extended_study/`](extended_study/):

```bash
cd extended_study
python stats.py               # significance tests from the saved results
python make_table_figure.py   # main table and label-budget figure
```

The original [report.pdf](report.pdf) is kept for reference. Its conclusions are superseded by the paper.

## Framework Overview

![GeoModRank Framework](geoModRank_framework.jpg)

*Figure 1: Synthetic data generation, spatial kNN graph construction, self-supervised training, embedding extraction, and downstream interpolation.*

The original pipeline:

1. Generates a deterministic synthetic geospatial dataset
2. Constructs a spatial kNN graph over regions
3. Trains a spatially-aware self-supervised model (GeoModRank)
4. Extracts 192-dimensional region embeddings
5. Evaluates them on interpolation with a 70/10/20 split, using Ridge and MLP predictors against coordinate-based baselines

## Reproducing the Original Report

```bash
git clone https://github.com/EkleTony/healthy-climate-ssl.git
cd healthy-climate-ssl

conda create -n geomodrank python=3.10
conda activate geomodrank
pip install -r requirements.txt

./run_all.sh
```

This runs data generation, graph construction, training, embedding export, evaluation, and the validation tests. Outputs are written to `data/v1_seed7/`, using seed **7**.

- **Python:** 3.10
- **Frameworks:** PyTorch, PyTorch Geometric
- **Hardware:** CPU only (8 cores, 8 GB RAM)

## Repository Contents

- `src/`, `configs/`, `run_all.sh`: original PyTorch pipeline
- `tests/`: validation tests (pytest)
- `extended_study/`: NumPy code and results for the paper
- `report.pdf`: original 3-page report, superseded by the paper

## AI Assistance Disclosure

**Original pipeline:** AI tools, including ChatGPT, were used for structural suggestions, documentation refinement, and minor refactoring. The modeling logic, mathematical formulation, dataset generation, and evaluation procedures were independently implemented, executed, and verified.

**Extended study:** Claude was used to write the NumPy re-implementation and run the additional experiments.

The author takes full responsibility for the correctness and reproducibility of this repository.