
import os
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.data import get_data_loaders
from src.model import VAE


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loss_function(reconstruction, x, mu, logvar):
    x = x.view(x.size(0), -1)

    reconstruction_loss = F.binary_cross_entropy(
        reconstruction.view(x.size(0), -1),
        x,
        reduction="sum"
    )

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_loss


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0

    for images, _ in loader:
        images = images.to(device)

        optimizer.zero_grad()

        reconstruction, mu, logvar = model(images)

        loss = loss_function(
            reconstruction,
            images,
            mu,
            logvar
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)

            reconstruction, mu, logvar = model(images)

            loss = loss_function(
                reconstruction,
                images,
                mu,
                logvar
            )

            total_loss += loss.item()

    return total_loss / len(loader.dataset)


def main():
    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    train_loader, test_loader = get_data_loaders(
        batch_size=128
    )

    model = VAE(
        input_dim=784,
        hidden_dim=400,
        latent_dim=2
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 15

    history = {
        "train_loss": [],
        "test_loss": []
    }

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    for epoch in range(epochs):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        test_loss = evaluate(
            model,
            test_loader,
            device
        )

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Test Loss: {test_loss:.4f}"
        )

    torch.save(
        model.state_dict(),
        "models/vae_mnist.pth"
    )

    with open(
        "reports/training_history.json",
        "w"
    ) as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed.")
    print("Model saved to models/vae_mnist.pth")
    print("History saved to reports/training_history.json")


if __name__ == "__main__":
    main()
