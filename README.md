# GSoC 2026 -- Optimal Transport for High Energy Physics

This repository contains the evaluation tasks for the **Google Summer of Code 2026** application to the [ML4SCI](https://ml4sci.org/) project on **Optimal Transport in High Energy Physics**.

Three tasks are addressed:

| Task | Description | Notebooks |
|------|-------------|-----------|
| **Common Task 1** | Variational Auto-Encoder for quark/gluon jet images | `03_*`, `03c_*`, `03d_*` |
| **Common Task 2** | Graph Neural Network for quark/gluon classification | `04a_*`, `04b_*`, `04c_*` |
| **Specific Task 4** | Autoencoder + Optimal Transport (MNIST and quark/gluon) | `05_*`, `06_*` |

Supporting notebooks: `01_EDA_and_Visualization` (exploratory analysis), `02_Preprocessing` / `02_Preprocessing_Kaggle` (data pipeline).

---

## Repository Structure

```
.
├── 01_EDA_and_Visualization.ipynb        # Exploratory data analysis
├── 02_Preprocessing.ipynb                # Local preprocessing pipeline
├── 02_Preprocessing_Kaggle.ipynb         # Kaggle-optimised preprocessing (chunked HDF5)
├── 03_VAE_Training_Experiments.ipynb      # VAE hyperparameter sweeps (Common Task 1)
├── 03c_VAE_Final_Training_Kaggle.ipynb    # Final VAE training on Kaggle GPU
├── 03d_VAE_Inference_Reconstruction_Kaggle.ipynb  # VAE inference + reconstruction visuals
├── 04a_GNN_Preprocessing_Kaggle.ipynb     # Image → point cloud → graph (Common Task 2)
├── 04b_GNN_Classification_Kaggle.ipynb    # DGCNN training + hyperparameter sweeps
├── 04c_GNN_Final_Training_Kaggle.ipynb    # Final DGCNN training
├── 05_AE_OT_MNIST.ipynb                  # AE + OT on MNIST (Specific Task 4)
├── 06_AE_OT_QuarkGluon.ipynb             # AE + OT on quark/gluon jets (Specific Task 4)
├── models/
│   ├── vae.py                            # Reusable VAE architecture
│   └── losses.py                         # VAELoss + BetaScheduler
├── requirements.txt
└── .gitignore
```

---

## Dataset

**Quark/Gluon jet dataset** (`quark-gluon_data-set_n139306.hdf5`):
- **139,306** jet events (balanced quark/gluon)
- **125 x 125 x 3** images per event -- three calorimeter channels: **ECAL**, **HCAL**, **Tracks**
- Physics scalars: transverse momentum (`pt`) and invariant mass (`m0`)
- Download: [Kaggle](https://www.kaggle.com/datasets/shobhiii/quark-gluon-dataset)

**Preprocessing pipeline** (notebooks `02_*`):
1. `log1p` transform for dynamic range compression (zeros preserved)
2. Per-channel standardisation (mean/std computed on log-domain)
3. Zero-padding from 125x125 to 128x128 (power-of-two for strided convolutions)
4. Stratified 85/15 train-test split with 5-fold cross-validation

---

## Common Task 1 -- Variational Auto-Encoder

> *Train a variational auto-encoder to learn the representation based on three image channels (ECAL, HCAL and Tracks). Show a side-by-side comparison of original and reconstructed events.*

### Architecture

Five-layer convolutional beta-VAE with symmetric encoder/decoder:

```
Encoder: 3→32→64→128→256→512 (stride-2, BatchNorm, LeakyReLU)
         → flatten → fc_mu, fc_logvar → latent (128-D)

Decoder: Linear → 512×4×4 → ConvTranspose2d ×4 → 3 channels (128×128)
```

### Training Strategy

| Hyperparameter | Value |
|----------------|-------|
| Latent dimension | 128 |
| Beta target | 0.1 (linear warmup over 15 epochs) |
| Reconstruction loss | MSE |
| Base channels | 32 |
| Optimiser | Adam, lr = 1e-4 |
| LR schedule | ReduceLROnPlateau (patience 5, factor 0.5) |
| Epochs | Up to 150, early stopping (patience 15, min 30 epochs) |
| Grad clipping | Global norm 5.0 |

Hyperparameters were selected via systematic sweeps over latent dimension, beta value, beta schedule, reconstruction loss type, and model width (notebook `03_VAE_Training_Experiments`).

### Results

| Metric | Value |
|--------|-------|
| Best val loss | **0.2568** (epoch 148 / 150) |
| Best val recon (MSE) | 0.2125 |
| Best val KL | 0.4433 |
| Test MSE (overall) | **0.2174** |
| Test MSE (Quark) | 0.2039 |
| Test MSE (Gluon) | 0.2308 |
| Silhouette score (quark vs gluon) | 0.0051 |
| Active latent dims (KL > 0.01) | 128 / 128 |

#### Side-by-Side Reconstruction

![Quark reconstruction](figures/vae_recon_quark.png)
![Gluon reconstruction](figures/vae_recon_gluon.png)

#### Training Curves

![VAE training curves](figures/vae_training_curves.png)

#### Latent Space

![Latent space t-SNE](figures/vae_latent_tsne.png)

---

## Common Task 2 -- Jets as Graphs (GNN Classification)

> *Convert images into point clouds by considering non-zero pixels. Cast into graph representations. Train a GNN model. Discuss performance.*

### Point Cloud Construction

Each jet image is converted to a point cloud by extracting **non-zero pixels** across all three channels. Each node carries **5 features**:

| Feature | Description |
|---------|-------------|
| `eta_norm` | Normalised row position (pseudorapidity proxy), [0, 1] |
| `phi_norm` | Normalised column position (azimuthal angle proxy), [0, 1] |
| `ECAL` | Standardised log1p ECAL intensity |
| `HCAL` | Standardised log1p HCAL intensity |
| `Tracks` | Standardised log1p Tracks intensity |

### Graph Representation

Edges are constructed **dynamically** at each network layer via **k-nearest neighbours** in the current feature space (not a fixed spatial graph). This follows the **Dynamic Graph CNN (DGCNN)** approach where the graph topology evolves as features are learned.

Edge messages use the concatenation `[x_i, x_j - x_i]` (node feature + relative difference), aggregated via **max pooling**.

### Architecture -- JetDGCNN

```
Input (5D node features)
  → DynamicEdgeConv(k=8, 48-D)
  → DynamicEdgeConv(k=8, 96-D)
  → DynamicEdgeConv(k=8, 192-D)
  → Skip connection: concat all layer outputs
  → Global mean + max pooling
  → MLP classifier: 192 → 96 → 1 (binary logit)
```

| Hyperparameter | Value |
|----------------|-------|
| k (neighbours) | 8 |
| Hidden dims | [48, 96, 192] |
| Pooling | mean + max (concatenated) |
| Dropout | 0.25 |
| Optimiser | AdamW, lr = 1e-3, weight_decay = 1e-4 |
| Loss | BCEWithLogitsLoss |
| Scheduler | Cosine annealing |
| Epochs | 20, early stopping (patience 3) |

Custom `PureDynEdgeConv` implementation in pure PyTorch (no PyTorch Geometric C++ extensions required).

### Results

| Metric | Gluon | Quark |
|--------|-------|-------|
| Precision | 0.66 | 0.76 |
| Recall | 0.83 | 0.57 |
| F1-score | 0.73 | 0.65 |

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **0.70** |
| Macro avg F1 | 0.69 |
| Weighted avg F1 | 0.69 |

### Discussion

The DGCNN architecture was chosen because it handles **variable-size point clouds** natively (no padding to a fixed grid) and the **dynamic k-NN** graph construction allows the model to discover task-relevant neighbourhood structures rather than relying on fixed spatial proximity. The skip connections across all EdgeConv layers capture both local and global jet substructure. Hyperparameter sweeps over `k`, network depth/width, pooling strategy, dropout, and learning rate were conducted in notebook `04b`.

The current model achieves 70% accuracy, which leaves room for improvement. The classification report shows an asymmetry -- gluon recall (0.83) is significantly higher than quark recall (0.57), suggesting the model struggles to identify the narrower radiation patterns of quark jets. Potential directions for improvement include:

- **Wider / deeper architecture:** The current config (`k=8`, hidden dims `[48, 96, 192]`) is relatively lean. Scaling to `[128, 256, 512]` or adding a fourth EdgeConv layer could increase representational capacity.
- **Longer training:** Only 20 epochs with patience 3 were used; a longer schedule with cosine warmup could allow better convergence.
- **Richer edge features:** Incorporating explicit spatial distances or energy ratios as edge attributes, beyond the default `[x_i, x_j - x_i]` messages.
- **Physics-aware features:** Conditioning on jet-level variables (`pt`, `m0`) or augmenting node features with local energy fractions.
- **Alternative GNN layers:** Experimenting with GAT-style attention or message-passing layers (e.g. GINConv) that may better capture the diffuse energy deposits characteristic of quark jets.

---

## Specific Task 4 -- Autoencoder with Optimal Transport

> *Build an autoencoder, apply to MNIST (2 digits). Map latent space to N(0,I) via OT and sample. (Bonus) Map Gaussian noise to latent space. Apply to quark/gluon dataset.*

### Approach

Two OT methods are implemented for mapping between the learned latent distribution and a standard Gaussian:

1. **Gaussian OT (Bures--Wasserstein):** Closed-form Monge map using the empirical mean and covariance of the latent codes. The forward map `T(z) = Sigma^{-1/2}(z - mu)` whitens the latent distribution to N(0,I); the inverse `T^{-1}(z) = Sigma^{1/2} z + mu` maps samples back.

2. **Sinkhorn OT (discrete):** Entropic regularisation (`reg=0.02`) on N=4,000 source/target samples with PCA dimensionality reduction (latent dim to 10-D) for tractable pairwise cost computation. Barycentric projection maps between distributions, with inverse PCA to recover the full latent dimension.

Both **Variation 1** (latent to N(0,I), sample, decode) and **Variation 2 / Bonus** (sample N(0,I), map to latent, decode) are implemented.

---

### Part A -- MNIST (Digits 3 and 8)

**Architecture:** Convolutional autoencoder (deterministic, no KL term)

```
Encoder: 1→32→64→128 (stride-2 Conv, BatchNorm, LeakyReLU)
         → flatten → Linear(2048 → 32)

Decoder: Linear(32 → 2048) → reshape 128×4×4
         → ConvTranspose2d ×3 → Sigmoid → 1 channel (28×28)
```

| Detail | Value |
|--------|-------|
| Parameters | 318,689 |
| Latent dim | 32 |
| Digits | 3 and 8 (13,966 images total) |
| Train / Test | 11,871 / 2,095 (85/15 stratified) |
| Optimiser | Adam, lr = 3e-4, weight_decay = 1e-5 |
| Augmentation | Random rotation +/-15 deg, translation +/-2 px |
| Loss | MSE |

#### Key Metrics

| Metric | Value |
|--------|-------|
| Best test MSE | **0.004782** |
| W2-squared (before OT) | **10.3246** |
| W2-squared (after Gaussian OT) | **0.000000** |

The Gaussian OT map achieves exact alignment (under the Gaussian assumption) as measured by the Bures--Wasserstein distance.

#### Reconstruction -- Original vs Decoded

![MNIST reconstruction](figures/mnist_reconstruction.png)

#### OT Latent Space Visualisation

![MNIST Gaussian OT displacement](figures/mnist_ot_gaussian.png)

#### Generation Comparison (All Methods)

![MNIST generation comparison](figures/mnist_generation_comparison.png)

---

### Part B -- Quark/Gluon Jets

**Architecture:** Convolutional autoencoder (deterministic), scaled up for 3-channel 128x128 inputs

```
Encoder: 3→32→64→128→256→512 (stride-2 Conv, BatchNorm, LeakyReLU)
         → flatten → Linear(8192 → 64)

Decoder: Linear(64 → 8192) → reshape 512×4×4
         → ConvTranspose2d ×5 → 3 channels (128×128)
```

| Detail | Value |
|--------|-------|
| Parameters | 6,633,411 |
| Latent dim | 64 |
| Data | 100,000 jets (50K quark + 50K gluon) |
| Train / Test | 85,000 / 15,000 (85/15 stratified) |
| Optimiser | Adam, lr = 1e-4 |
| Augmentation | Random rotation +/-15 deg, translation +/-2 px |
| Loss | MSE |
| Epochs | 100 |

#### Key Metrics

| Metric | Value |
|--------|-------|
| Best test MSE | **0.186832** |
| W2-squared (before OT) | **1027.0687** |
| W2-squared (after Gaussian OT) | **0.000000** |

#### Reconstruction -- Original vs Decoded (ECAL / HCAL / Tracks)

![Quark/Gluon reconstruction](figures/qg_reconstruction.png)

#### OT Latent Space Visualisation

![Quark/Gluon Gaussian OT displacement](figures/qg_ot_gaussian.png)

#### Generation Comparison (All Methods)

![Quark/Gluon generation comparison](figures/qg_generation_comparison.png)

---

## Installation

**Requirements:** Python 3.12+

```bash
# Clone the repository
git clone https://github.com/shobhit9sept/Optimal-Transport-for-High-Energy-Physics.git
cd Optimal-Transport-for-High-Energy-Physics

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Datasets

| Dataset | Link | Used by |
|---------|------|---------|
| Quark-Gluon raw (HDF5) | [Kaggle](https://www.kaggle.com/datasets/shobhiii/quark-gluon-dataset) | `01`, `02`, `05`, `06` |
| Preprocessed bundle | Output of [`02_Preprocessing_Kaggle`](https://www.kaggle.com/code/shobhiii/final-vae-training-and-inference) | `03c`, `03d`, `04a` |
| VAE trained weights | Output of [`03c_VAE_Final_Training`](https://www.kaggle.com/code/shobhiii/final-vae-training-and-inference) | `03d` |

For local runs, download the raw HDF5 file and place it in the project root:

```
quark-gluon_data-set_n139306.hdf5
```

MNIST is downloaded automatically by `torchvision` on first run.

---

## How to Run

The notebooks are numbered in execution order. Notebooks suffixed with `_Kaggle` are designed for Kaggle GPU runtimes but will run locally with sufficient memory (~20 GB RAM for the full dataset).

| Step | Notebook | Notes |
|------|----------|-------|
| 1 | `01_EDA_and_Visualization` | Exploratory analysis (optional) |
| 2 | `02_Preprocessing` or `02_Preprocessing_Kaggle` | Generates preprocessed data |
| 3 | `03_VAE_Training_Experiments` | VAE sweeps (Common Task 1) |
| 4 | `03c_VAE_Final_Training_Kaggle` | Final VAE training |
| 5 | `03d_VAE_Inference_Reconstruction_Kaggle` | VAE reconstruction + latent export |
| 6 | `04a_GNN_Preprocessing_Kaggle` | Point cloud extraction (Common Task 2) |
| 7 | `04b_GNN_Classification_Kaggle` | GNN sweeps |
| 8 | `04c_GNN_Final_Training_Kaggle` | Final GNN training |
| 9 | `05_AE_OT_MNIST` | AE + OT on MNIST (Specific Task 4) |
| 10 | `06_AE_OT_QuarkGluon` | AE + OT on quark/gluon (Specific Task 4) |

Notebooks `05` and `06` are **self-contained** (load raw data, train, and apply OT in a single notebook) and can be run independently.

---

## Author

**Shobhit Gupta**
GSoC 2026 -- ML4SCI / Optimal Transport for High Energy Physics
