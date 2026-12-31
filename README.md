# Disease information across scales informs sensing system and deep learning model design for hyperspectral detection of plant diseases

MATLAB code and reconstructed multiscale hyperspectral datasets for the computational figures in the manuscript.

## Requirements

MATLAB R2026a or later, Deep Learning Toolbox, and Statistics and Machine Learning Toolbox (including `umap`).

## Implementation

1. Download and extract this repository to a local folder.
2. Open `multiscale_disease_analysis.m` in the MATLAB Live Editor.
3. Click **Run** to train the models and display Figures 1–4 and Supplementary Figures 2–3. Full model training can be computationally intensive.

## Datasets and models

`MultiscaleDatasets/` contains the reconstructed MATLAB datasets: `Leaf.mat`, `GC.mat` (ground canopy), and `UAS.mat` (unmanned aerial system). The three datasets contain 339 matched measurement sequences from 113 plots, with three measurements per plot. Leaf, GC, and UAS contain 5, 5, and 6 acquisition dates and 995, 1024, and 599 spectral channels, respectively. Categorical labels 0 and 1 correspond to ratings 0–2 and 3–7, respectively. Approximate wavelength coordinates are uniformly spaced across 350–2500 nm (Leaf and GC) and 400–2500 nm (UAS). The temporal cross-scale analysis uses UAS date slots 2–6.

The `Code/` folder contains data preprocessing, model training, evaluation, and figure generation. Models comprise the single-scale baseline, shared representation (SR), scale-specific representation (SSR), and shared–scale-specific representation (SSSR). SSSR combines a shared branch and a scale-specific (private) branch. Ten repeated plot-grouped partitions are used; measurements from the same plot remain together. UMAP layouts may vary between runs.

Figures are displayed in the live script; intermediate calculations are temporary.
