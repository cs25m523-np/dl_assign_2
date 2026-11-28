import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from dataloader import get_cifar10
from utils import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == "__main__":

    train_loader, test_loader = get_cifar10(batchsize=128)

    # MobileNetV2 with a 10-class CIFAR-10 output layer.
    model = mobilenet_v2(weights=None, num_classes=10)
    model.to(device)

    epochs = 300
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.07, momentum=0.9,
        weight_decay=5e-4, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    # Store epoch metrics for the report curves.
    train_losses = []
    train_accuracies = []
    test_accuracies = []

    os.makedirs("./checkpoints", exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            batch_size = targets.size(0)
            train_loss += loss.item() * batch_size
            _, predicted = outputs.max(1)
            total += batch_size
            correct += predicted.eq(targets).sum().item()

        train_loss = train_loss / total
        train_acc = 100.0 * correct / total
        test_acc = evaluate(model, test_loader, device)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)

        print(
            f"Epoch {epoch + 1:3d}/{epochs}: "
            f"Loss={train_loss:.4f} | "
            f"Train Acc={train_acc:.2f}% | "
            f"Test Acc={test_acc:.2f}%"
        )
        scheduler.step()

    # Final top-1 accuracy is the accuracy after the final training epoch.
    final_test_acc = evaluate(model, test_loader, device)
    print(f"Final Test Top-1 Accuracy={final_test_acc:.2f}%")

    checkpoint_path = "./checkpoints/mobilenet_v2_cifar10.pth"
    torch.save(model.state_dict(), checkpoint_path)

    # Plot training loss and training/test top-1 accuracy over epochs.
    epoch_numbers = range(1, epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epoch_numbers, train_losses)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epoch_numbers, train_accuracies, label="Train")
    axes[1].plot(epoch_numbers, test_accuracies, label="Test")
    axes[1].set_title("Top-1 Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    curves_path = "./checkpoints/training_curves.png"
    fig.savefig(curves_path, dpi=160)
    plt.close(fig)

    print(f"Saved model to {checkpoint_path}")
    print(f"Saved loss/accuracy curves to {curves_path}")

