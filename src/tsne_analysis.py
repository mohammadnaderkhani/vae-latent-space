
import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE


def main():
    data = np.load("reports/latent_data.npz")

    latent_vectors = data["latent_vectors"]
    labels = data["labels"]

    np.random.seed(42)

    indices = np.random.choice(
        len(latent_vectors),
        size=5000,
        replace=False
    )

    selected_vectors = latent_vectors[indices]
    selected_labels = labels[indices]

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=42
    )

    tsne_vectors = tsne.fit_transform(selected_vectors)

    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        tsne_vectors[:, 0],
        tsne_vectors[:, 1],
        c=selected_labels,
        cmap="tab10",
        s=6,
        alpha=0.6
    )

    plt.colorbar(scatter, ticks=range(10))
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.title("t-SNE Visualization of VAE Latent Space")

    plt.savefig(
        "outputs/figures/tsne_latent_space.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("t-SNE analysis completed.")
    print("Visualization saved successfully.")


if __name__ == "__main__":
    main()
