
import os
import numpy as np
import torch

from src.data import get_data_loaders
from src.model import VAE
from src.train import loss_function


def test_dataset_loading():
    train_loader, test_loader = get_data_loaders()

    assert len(train_loader.dataset) == 60000
    assert len(test_loader.dataset) == 10000


def test_model_training_pipeline():
    model = VAE(latent_dim=2)

    images = torch.rand(8, 1, 28, 28)

    reconstruction, mu, logvar = model(images)

    loss = loss_function(
        reconstruction,
        images,
        mu,
        logvar
    )

    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_saved_model_exists():
    assert os.path.exists("models/vae_mnist.pth")


def test_latent_data():
    assert os.path.exists("reports/latent_data.npz")

    data = np.load("reports/latent_data.npz")

    assert data["latent_vectors"].shape == (10000, 2)
    assert data["labels"].shape == (10000,)


def test_generated_outputs():
    assert os.path.exists(
        "outputs/figures/generated_samples.png"
    )

    assert os.path.exists(
        "outputs/figures/interpolation_4_to_9.png"
    )


def test_latent_space_visualization():
    assert os.path.exists(
        "outputs/figures/latent_space.png"
    )


def test_distance_analysis():
    assert os.path.exists(
        "reports/class_distances.csv"
    )

    distances = np.loadtxt(
        "reports/class_distances.csv",
        delimiter=",",
        skiprows=1,
        usecols=range(1, 11)
    )

    assert distances.shape == (10, 10)
    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0)
