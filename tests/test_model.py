
import torch

from src.model import VAE


def test_vae_output_shapes():
    model = VAE(latent_dim=2)

    x = torch.rand(16, 1, 28, 28)

    reconstruction, mu, logvar = model(x)

    assert reconstruction.shape == (16, 1, 28, 28)
    assert mu.shape == (16, 2)
    assert logvar.shape == (16, 2)


def test_reconstruction_range():
    model = VAE()

    x = torch.rand(8, 1, 28, 28)

    reconstruction, _, _ = model(x)

    assert reconstruction.min() >= 0
    assert reconstruction.max() <= 1


def test_vae_backward():
    model = VAE()

    x = torch.rand(8, 1, 28, 28)

    reconstruction, mu, logvar = model(x)

    loss = (
        torch.nn.functional.binary_cross_entropy(
            reconstruction,
            x,
            reduction="sum"
        )
        +
        -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp()
        )
    )

    loss.backward()

    assert model.fc_mu.weight.grad is not None
    assert model.fc_logvar.weight.grad is not None
