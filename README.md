# VAE Latent Space Analysis on MNIST

A PyTorch implementation of a **Variational Autoencoder (VAE)** trained on the MNIST handwritten digit dataset. This project explores latent space representation, image reconstruction, generative sampling, and mathematical analysis of learned representations.

## Overview

Variational Autoencoders are generative deep learning models that learn probabilistic representations of input data in a lower-dimensional latent space.

In this project, a VAE with a **2-dimensional latent space** is trained on MNIST to investigate how handwritten digits are encoded, reconstructed, and generated.

### Key Features

- VAE architecture implemented using PyTorch.
- Training and evaluation on MNIST.
- Image reconstruction and loss visualization.
- 2D latent space visualization.
- Class-wise statistical analysis of latent representations.
- Euclidean distance analysis between digit classes.
- Gaussian distribution fitting and likelihood analysis.
- t-SNE visualization of latent representations.
- Random sample generation and latent space interpolation.
- Automated tests for model and pipeline components.

## Model Architecture

The model consists of three main components:

1. **Encoder:** Maps an input image into the mean and log-variance of a latent Gaussian distribution.
2. **Reparameterization:** Samples a latent vector using the reparameterization trick.
3. **Decoder:** Reconstructs an image from the sampled latent vector.

### Architecture Configuration

| Parameter | Value |
|---|---:|
| Input dimensions | 784 |
| Hidden dimensions | 400 |
| Latent dimensions | 2 |
| Activation | ReLU |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Training epochs | 15 |
| Batch size | 128 |

### Mathematical Formulation

The encoder estimates the parameters of the latent distribution:

$$
q_\phi(z|x)=\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))
$$

The reparameterization trick enables backpropagation through the sampling operation:

$$
z=\mu+\sigma\odot\epsilon
$$

where:

$$
\epsilon\sim\mathcal{N}(0,I)
$$

The VAE objective combines reconstruction loss and KL divergence:

$$
\mathcal{L} =
\mathcal{L}_{BCE} +
D_{KL}(q_\phi(z|x)\|p(z))
$$

This objective encourages the model to reconstruct input images while organizing latent representations around a standard normal prior.

## Dataset

The project uses the **MNIST handwritten digit dataset**.

| Property | Value |
|---|---:|
| Training images | 60,000 |
| Test images | 10,000 |
| Image dimensions | 28 × 28 |
| Number of classes | 10 |
| Pixel range | 0–1 |

Images are converted to PyTorch tensors and normalized to the range [0, 1].

## Project Structure

```text
vae-latent-space/
│
├── data/
│
├── models/
│
├── outputs/
│   └── figures/
│
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── visualize.py
│   ├── latent_analysis.py
│   ├── latent_metrics.py
│   ├── tsne_analysis.py
│   └── generate.py
│
├── tests/
│   ├── __init__.py
│   ├── test_model.py
│   └── test_pipeline.py
│
├── main.py
├── requirements.txt
└── .gitignore
```

## Visualizations and Analysis

### 1. Training Loss

Training and evaluation loss curves are used to examine the model's learning behavior.

![Training Loss Curve](outputs/figures/loss_curve.png)

### 2. Image Reconstruction

The model reconstructs handwritten digits from their latent representations.

![Reconstruction Results](outputs/figures/reconstructions.png)

### 3. Latent Space Visualization

The learned 2D latent representations are visualized using the encoder's mean vectors. Each color represents a different digit class.

![Latent Space](outputs/figures/latent_space.png)

### 4. Class Distance Analysis

Euclidean distances between class mean vectors are calculated to investigate how digit classes are positioned in the latent space.

![Class Distances](outputs/figures/class_distances.png)

### 5. t-SNE Visualization

t-SNE is applied to a subset of latent representations to explore local neighborhood structures and class distributions.

![t-SNE Latent Space](outputs/figures/tsne_latent_space.png)

### 6. Generated Samples

Random latent vectors sampled from a standard normal distribution are passed through the decoder to generate new handwritten digit images.

![Generated Samples](outputs/figures/generated_samples.png)

### 7. Latent Space Interpolation

Interpolation is performed between selected latent representations of digits 4 and 9.

![Interpolation Results](outputs/figures/interpolation_4_to_9.png)

## Key Findings

- The 2D latent space learns partially separated clusters for different digit classes.
- Some classes, such as digits 0 and 1, show relatively distinguishable distributions.
- Other classes exhibit considerable overlap.
- The closest class means are digits 4 and 9, with a Euclidean distance of approximately **0.4228**.
- Digits 5 and 8 are another close pair, with a distance of approximately **0.4389**.
- The t-SNE visualization provides additional insight into local relationships between latent representations.
- Random sampling demonstrates the generative capability of the trained decoder.

These observations suggest that the learned latent space captures meaningful patterns, although the 2D representation does not fully separate all digit classes.

## Limitations

- A 2-dimensional latent space restricts the model's representation capacity.
- Some reconstructed digits differ noticeably from their original inputs.
- Overlapping latent distributions make certain digit classes difficult to distinguish.
- Interpolation between the selected examples of digits 4 and 9 did not produce a smooth visual transition; intermediate samples predominantly resembled digit 9.

These observations highlight the limitations of a compact latent representation and provide opportunities for further experimentation.

## Installation

Clone the repository:

```bash
git clone https://github.com/mohammadnaderkhani/vae-latent-space.git
cd vae-latent-space
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the following modules from the repository root.

### Train the VAE

```bash
python -m src.train
```

### Generate Training Visualizations

```bash
python -m src.visualize
```

### Analyze Latent Representations

```bash
python -m src.latent_analysis
```

### Calculate Class Distances and Gaussian Statistics

```bash
python -m src.latent_metrics
```

### Run t-SNE Analysis

```bash
python -m src.tsne_analysis
```

### Generate Samples and Interpolation Results

```bash
python -m src.generate
```

The MNIST dataset is downloaded automatically when required. The trained model and analysis outputs are saved in their corresponding project directories.

## Testing

Run the automated test suite:

```bash
python -m pytest tests/ -v
```

### Current Test Results

**10 tests passed**

Additional project checks:

```bash
python -m compileall -q src tests main.py
pip check
```

All 10 automated tests passed, and both compilation and dependency checks completed successfully.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pytest

## Learning Objectives

This project explores practical concepts in generative deep learning, including:

- Variational inference
- Latent variable modeling
- The reparameterization trick
- KL divergence
- Reconstruction loss
- Probabilistic generative modeling
- Dimensionality reduction
- Statistical analysis of learned representations

---

**Project:** VAE Latent Space Analysis on MNIST  
**Focus:** Generative AI · Deep Learning · Probabilistic Modeling  
**Framework:** PyTorch