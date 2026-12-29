
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_latent_data():
    data = np.load("reports/latent_data.npz")

    return data["latent_vectors"], data["labels"]


def calculate_class_statistics(latent_vectors, labels):
    means = []
    covariances = []

    for digit in range(10):
        class_vectors = latent_vectors[labels == digit]

        mean = np.mean(class_vectors, axis=0)
        covariance = np.cov(class_vectors, rowvar=False)

        means.append(mean)
        covariances.append(covariance)

        print(f"\nDigit {digit}")
        print("Mean:", mean)
        print("Covariance:\n", covariance)

    return np.array(means), np.array(covariances)


def calculate_pairwise_distances(means):
    distances = np.zeros((10, 10))

    for i in range(10):
        for j in range(10):
            distances[i, j] = np.linalg.norm(
                means[i] - means[j]
            )

    return distances


def plot_distance_matrix(distances):
    plt.figure(figsize=(9, 7))

    plt.imshow(distances, cmap="viridis")
    plt.colorbar(label="Euclidean Distance")

    plt.xticks(range(10))
    plt.yticks(range(10))

    plt.xlabel("Digit")
    plt.ylabel("Digit")
    plt.title("Pairwise Distances Between Digit Classes")

    for i in range(10):
        for j in range(10):
            plt.text(
                j, i,
                f"{distances[i, j]:.2f}",
                ha="center",
                va="center",
                color="white"
            )

    plt.savefig(
        "outputs/figures/class_distances.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def evaluate_gaussian_fit(latent_vectors, labels, means, covariances):
    results = []

    for digit in range(10):
        class_vectors = latent_vectors[labels == digit]

        covariance = covariances[digit] + np.eye(2) * 1e-6

        inverse = np.linalg.inv(covariance)
        sign, log_det = np.linalg.slogdet(covariance)

        centered = class_vectors - means[digit]

        mahalanobis = np.sum(
            (centered @ inverse) * centered,
            axis=1
        )

        log_likelihood = -0.5 * (
            2 * np.log(2 * np.pi)
            + log_det
            + mahalanobis
        )

        average_log_likelihood = np.mean(log_likelihood)

        results.append({
            "digit": digit,
            "average_log_likelihood": average_log_likelihood
        })

        print(
            f"Digit {digit}: "
            f"Average Gaussian Log-Likelihood = "
            f"{average_log_likelihood:.4f}"
        )

    return pd.DataFrame(results)


def main():
    latent_vectors, labels = load_latent_data()

    means, covariances = calculate_class_statistics(
        latent_vectors,
        labels
    )

    distances = calculate_pairwise_distances(means)

    plot_distance_matrix(distances)

    distance_df = pd.DataFrame(
        distances,
        index=range(10),
        columns=range(10)
    )

    distance_df.to_csv(
        "reports/class_distances.csv"
    )

    gaussian_results = evaluate_gaussian_fit(
        latent_vectors,
        labels,
        means,
        covariances
    )

    gaussian_results.to_csv(
        "reports/gaussian_fit.csv",
        index=False
    )

    print("\nAnalysis completed.")

    print("\nClosest class pairs:")

    pairs = []

    for i in range(10):
        for j in range(i + 1, 10):
            pairs.append((distances[i, j], i, j))

    for distance, digit_a, digit_b in sorted(pairs)[:5]:
        print(
            f"Digits {digit_a} and {digit_b}: "
            f"{distance:.4f}"
        )


if __name__ == "__main__":
    main()
