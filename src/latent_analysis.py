
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.data import get_data_loaders
from src.model import VAE


def extract_latent_space(model, loader, device):
    model.eval()

    latent_vectors = []
    labels_list = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            mu, logvar = model.encode(images)

            latent_vectors.append(mu.cpu().numpy())
            labels_list.append(labels.numpy())

    latent_vectors = np.concatenate(latent_vectors)
    labels = np.concatenate(labels_list)

    return latent_vectors, labels


def plot_latent_space(latent_vectors, labels):
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        latent_vectors[:, 0],
        latent_vectors[:, 1],
        c=labels,
        cmap="tab10",
        s=5,
        alpha=0.6
    )

    plt.colorbar(scatter, ticks=range(10))
    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.title("VAE Latent Space - MNIST")

    plt.savefig(
        "outputs/figures/latent_space.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def calculate_class_statistics(latent_vectors, labels):
    statistics = {}

    for digit in range(10):
        class_vectors = latent_vectors[labels == digit]

        mean = np.mean(class_vectors, axis=0)
        variance = np.var(class_vectors, axis=0)

        statistics[digit] = {
            "mean": mean,
            "variance": variance,
            "count": len(class_vectors)
        }

        print(f"\nDigit: {digit}")
        print("Mean:", mean)
        print("Variance:", variance)
        print("Samples:", len(class_vectors))

    return statistics


def main():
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

    latent_vectors, labels = extract_latent_space(
        model,
        test_loader,
        device
    )

    plot_latent_space(latent_vectors, labels)

    calculate_class_statistics(
        latent_vectors,
        labels
    )

    np.savez(
        "reports/latent_data.npz",
        latent_vectors=latent_vectors,
        labels=labels
    )

    print("\nLatent space analysis completed.")


if __name__ == "__main__":
    main()
