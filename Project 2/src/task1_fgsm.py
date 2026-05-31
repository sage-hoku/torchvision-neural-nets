"""
task1_fgsm.py
Untargeted FGSM attack on an MNIST CNN classifier.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
os.makedirs("outputs", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# region Model
# Model - matches the architecture from the PyTorch FGSM tutorial
# https://pytorch.org/tutorials/beginner/fgsm_tutorial.html
# ---------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# ---------------------------------------------------------------------------
# region FGSM attack helper
# ---------------------------------------------------------------------------
def fgsm_attack(image, epsilon, data_grad):
    """
    Perturb *image* by epsilon in the direction of the sign of *data_grad*.

    Parameters
    ----------
    image     : torch.Tensor  - input image, shape (1, 1, H, W), in [0, 1]
    epsilon   : float         - perturbation magnitude
    data_grad : torch.Tensor  - gradient of the loss w.r.t. image

    Returns
    -------
    perturbed_image : torch.Tensor - adversarial image clipped to [0, 1]
    """
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


# ---------------------------------------------------------------------------
# region Training
# ---------------------------------------------------------------------------
def train(model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 200 == 0:
            print(f"  Train Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}]"
                  f"  Loss: {loss.item():.4f}")


def train_and_save_model():
    """Train the CNN on MNIST and save weights to outputs/mnist_cnn.pt."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root="data", train=True,  download=True, transform=transform)
    train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

    model = Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 6):          # 5 epochs is sufficient for >99 % accuracy
        train(model, device, train_loader, optimizer, epoch)

    torch.save(model.state_dict(), "outputs/mnist_cnn.pt")
    print("Model weights saved to outputs/mnist_cnn.pt")
    return model


# ---------------------------------------------------------------------------
# region Evaluation
# ---------------------------------------------------------------------------
def test_fgsm(model, device, test_loader, epsilon):
    """
    Evaluate model accuracy under FGSM attack at a given epsilon.

    Returns
    -------
    accuracy          : float
    adversarial_examples : list of (original_image, adv_image, true_label, adv_label)
    """
    correct = 0
    adv_examples = []

    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        data.requires_grad = True

        output = model(data)
        init_pred = output.max(1, keepdim=True)[1]

        # Only attack correctly classified samples
        correct_mask = init_pred.squeeze() == target
        if correct_mask.sum() == 0:
            continue

        loss = F.nll_loss(output, target)
        model.zero_grad()
        loss.backward()
        data_grad = data.grad.data

        perturbed_data = fgsm_attack(data, epsilon, data_grad)

        output2 = model(perturbed_data)
        final_pred = output2.max(1, keepdim=True)[1]

        for i in range(len(target)):
            if not correct_mask[i]:
                continue
            if final_pred[i].item() == target[i].item():
                correct += 1
            if len(adv_examples) < 5:
                adv_examples.append((
                    data[i].squeeze().detach().cpu().numpy(),
                    perturbed_data[i].squeeze().detach().cpu().numpy(),
                    target[i].item(),
                    final_pred[i].item(),
                ))

    # Denominator = total correctly classified samples (approximated as dataset size
    # because we only loop over correctly-classified ones)
    total_correct_initial = sum(
        (model(d.to(device)).max(1)[1] == t.to(device)).sum().item()
        for d, t in test_loader
    )
    accuracy = correct / max(total_correct_initial, 1)
    return accuracy, adv_examples


# ---------------------------------------------------------------------------
# region Main
# ---------------------------------------------------------------------------
def main():
    # ---- Load / train model ----
    if os.path.exists("outputs/mnist_cnn.pt"):
        print("Loading existing model weights ...")
        model = Net().to(device)
        model.load_state_dict(torch.load("outputs/mnist_cnn.pt", map_location=device))
    else:
        print("Training model ...")
        model = train_and_save_model()

    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    accuracies = []
    examples_per_eps = []

    for eps in epsilons:
        print(f"Evaluating epsilon={eps} ...")
        acc, adv_ex = test_fgsm(model, device, test_loader, eps)
        accuracies.append(acc)
        examples_per_eps.append(adv_ex)
        print(f"  Accuracy: {acc * 100:.2f} %")

    # ---- Figure 1: accuracy vs epsilon ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epsilons, [a * 100 for a in accuracies], "o-", linewidth=2, color="steelblue")
    ax.set_xlabel("Epsilon", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("FGSM Attack: Accuracy vs. Epsilon", fontsize=13)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig("outputs/task1_accuracy_vs_epsilon.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task1_accuracy_vs_epsilon.png")

    # ---- Figure 2: grid of adversarial examples ----
    n_cols = 5
    n_rows = len(epsilons)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.2))

    for row_idx, (eps, examples) in enumerate(zip(epsilons, examples_per_eps)):
        for col_idx in range(n_cols):
            ax = axes[row_idx][col_idx]
            if col_idx < len(examples):
                _, adv_img, true_lbl, pred_lbl = examples[col_idx]
                ax.imshow(adv_img, cmap="gray", vmin=0, vmax=1)
                color = "green" if pred_lbl == true_lbl else "red"
                ax.set_title(f"ε={eps}\nTrue:{true_lbl} Pred:{pred_lbl}",
                             fontsize=7, color=color)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("FGSM Adversarial Examples", fontsize=13)
    fig.tight_layout()
    fig.savefig("outputs/task1_adversarial_examples.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task1_adversarial_examples.png")


main()
