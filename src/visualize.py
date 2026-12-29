
import json
import torch
import matplotlib.pyplot as plt

from src.data import get_data_loaders
from src.model import VAE


def plot_loss():
    with open("reports/training_history.json", "r") as file:
        history = json.load(file)

    plt.figure(figsize=(9, 5))

    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["test_loss"], label="Test Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss per Image")
    plt.title("VAE Training and Test Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        "outputs/figures/loss_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_reconstructions():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_data_loaders()

    model = VAE(
        input_dim=784,
        hidden_dim=400,
        latent_dim=2
    ).to(device)

    model.load_state_dict(
        torch.load(
            "models/vae_mnist.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    images, labels = next(iter(test_loader))
    images = images[:10].to(device)

    with torch.no_grad():
        reconstructions, _, _ = model(images)

    images = images.cpu()
    reconstructions = reconstructions.cpu()

    fig, axes = plt.subplots(2, 10, figsize=(15, 4))

    for i in range(10):
        axes[0, i].imshow(images[i].squeeze(), cmap="gray")
        axes[0, i].set_title(f"Original: {labels[i].item()}")
        axes[0, i].axis("off")

        axes[1, i].imshow(
            reconstructions[i].squeeze(),
            cmap="gray"
        )
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")

    plt.tight_layout()

    plt.savefig(
        "outputs/figures/reconstructions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():
    plot_loss()
    plot_reconstructions()

    print("Visualizations saved successfully.")


if __name__ == "__main__":
    main()
