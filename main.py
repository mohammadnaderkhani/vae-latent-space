
import torch

from src.data import get_data_loaders


def main():
    train_loader, test_loader = get_data_loaders()

    images, labels = next(iter(train_loader))

    print("Training samples:", len(train_loader.dataset))
    print("Testing samples:", len(test_loader.dataset))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Pixel range:", images.min().item(), images.max().item())
    print("Unique labels:", torch.unique(labels).tolist())


if __name__ == "__main__":
    main()
