"""
task2_targeted.py
Targeted FGSM attack: force every non-5 digit to be classified as 5.
"""

import os
import sys
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
os.makedirs("outputs", exist_ok=True)

# ---- Verify that task1 weights exist ----
WEIGHTS_PATH = "outputs/mnist_cnn.pt"
if not os.path.exists(WEIGHTS_PATH):
    print(
        f"ERROR: Model weights not found at '{WEIGHTS_PATH}'.\n"
        "Please run task1_fgsm.py first to train and save the model."
    )
    sys.exit(1)

# ---- Reuse model class and fgsm_attack from task1 ----
from task1_fgsm import Net, fgsm_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_CLASS = 5


# ---------------------------------------------------------------------------
# Targeted FGSM attack helper
# ---------------------------------------------------------------------------
def targeted_fgsm_attack(image, epsilon, data_grad):
    """
    Targeted variant of FGSM: *subtract* the signed gradient to minimise the
    loss toward the target class (driving the prediction toward TARGET_CLASS).

    Parameters
    ----------
    image     : torch.Tensor  – input image in [0, 1]
    epsilon   : float         – perturbation magnitude
    data_grad : torch.Tensor  – gradient of the loss w.r.t. image (computed
                                with the target label, not the true label)

    Returns
    -------
    perturbed_image : torch.Tensor – adversarial image clipped to [0, 1]
    """
    sign_data_grad = data_grad.sign()
    perturbed_image = image - epsilon * sign_data_grad   # subtract → minimise target loss
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------
def test_targeted(model, device, test_loader, epsilon):
    """
    Evaluate targeted attack success rate at a given epsilon.

    Only attacks samples that:
      1. Have a true label != TARGET_CLASS
      2. Are initially classified correctly by the model

    Returns
    -------
    success_rate   : float  (fraction of eligible samples predicted as TARGET_CLASS)
    per_class_data : dict[true_label -> (orig_img, adv_img, pred_after_attack)]
                     one example per true class (for visualisation)
    """
    successes = 0
    total_eligible = 0
    per_class_data = {}   # true_label -> (orig_np, adv_np, final_pred)

    target_tensor_template = torch.tensor([TARGET_CLASS], dtype=torch.long).to(device)

    for data, labels in test_loader:
        data, labels = data.to(device), labels.to(device)
        data.requires_grad = True

        # --- initial prediction ---
        with torch.no_grad():
            init_output = model(data)
        init_pred = init_output.max(1)[1]

        for i in range(len(labels)):
            true_lbl = labels[i].item()
            # Skip if true label is already TARGET_CLASS
            if true_lbl == TARGET_CLASS:
                continue
            # Skip if model already misclassifies
            if init_pred[i].item() != true_lbl:
                continue

            total_eligible += 1

            # Single-sample forward pass with gradient enabled
            img = data[i:i+1].detach().clone().requires_grad_(True)
            output = model(img)
            target_lbl = target_tensor_template.expand(1)
            loss = F.nll_loss(output, target_lbl)
            model.zero_grad()
            loss.backward()
            img_grad = img.grad.data

            adv_img = targeted_fgsm_attack(img, epsilon, img_grad)

            with torch.no_grad():
                adv_output = model(adv_img)
            final_pred = adv_output.max(1)[1].item()

            if final_pred == TARGET_CLASS:
                successes += 1

            # Store one representative example per true class
            if true_lbl not in per_class_data:
                per_class_data[true_lbl] = (
                    data[i].squeeze().detach().cpu().numpy(),
                    adv_img.squeeze().detach().cpu().numpy(),
                    final_pred,
                )

    success_rate = successes / max(total_eligible, 1)
    return success_rate, per_class_data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    model = Net().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)

    epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    success_rates = []
    per_class_data_by_eps = {}

    for eps in epsilons:
        print(f"Evaluating targeted attack at epsilon={eps} …")
        sr, pc_data = test_targeted(model, device, test_loader, eps)
        success_rates.append(sr)
        per_class_data_by_eps[eps] = pc_data
        print(f"  Targeted success rate: {sr * 100:.2f} %")

    # ---- Figure 1: success rate vs epsilon ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epsilons, [s * 100 for s in success_rates], "o-", linewidth=2, color="darkorange")
    ax.set_xlabel("Epsilon", fontsize=12)
    ax.set_ylabel("Targeted Success Rate (%)", fontsize=12)
    ax.set_title(f"Targeted FGSM: Success Rate vs. Epsilon (target = {TARGET_CLASS})", fontsize=13)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig("outputs/task2_success_rate_vs_epsilon.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task2_success_rate_vs_epsilon.png")

    # ---- Figure 2: two-row grid at highest epsilon ----
    max_eps = epsilons[-1]
    pc_data_max = per_class_data_by_eps[max_eps]
    true_classes = sorted(pc_data_max.keys())   # 0-9 except 5

    n_classes = len(true_classes)
    fig, axes = plt.subplots(2, n_classes, figsize=(n_classes * 2.0, 4.5))
    fig.suptitle(f"Targeted FGSM at ε={max_eps}  (target={TARGET_CLASS})", fontsize=12)

    for col, tc in enumerate(true_classes):
        orig_np, adv_np, final_pred = pc_data_max[tc]
        success = (final_pred == TARGET_CLASS)
        color = "green" if success else "red"

        # Top row: original
        axes[0][col].imshow(orig_np, cmap="gray", vmin=0, vmax=1)
        axes[0][col].set_title(f"Orig:{tc}", fontsize=8)
        axes[0][col].axis("off")

        # Bottom row: adversarial
        axes[1][col].imshow(adv_np, cmap="gray", vmin=0, vmax=1)
        axes[1][col].set_title(f"Pred:{final_pred}", fontsize=8, color=color)
        axes[1][col].axis("off")

    axes[0][0].set_ylabel("Original", fontsize=9)
    axes[1][0].set_ylabel("Adversarial", fontsize=9)
    fig.tight_layout()
    fig.savefig("outputs/task2_two_row_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task2_two_row_comparison.png")

    # ---- Figure 3: full grid rows=epsilon, cols=true class ----
    n_rows = len(epsilons)
    fig, axes = plt.subplots(n_rows, n_classes, figsize=(n_classes * 1.8, n_rows * 1.8))
    fig.suptitle(f"Targeted FGSM Full Grid (target={TARGET_CLASS})", fontsize=12)

    for row_idx, eps in enumerate(epsilons):
        pc_data = per_class_data_by_eps[eps]
        all_classes_eps = sorted(c for c in range(10) if c != TARGET_CLASS)
        for col_idx, tc in enumerate(all_classes_eps):
            ax = axes[row_idx][col_idx]
            if tc in pc_data:
                _, adv_np, final_pred = pc_data[tc]
                success = (final_pred == TARGET_CLASS)
                color = "green" if success else "red"
                ax.imshow(adv_np, cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"ε={eps}\n{tc}→{final_pred}", fontsize=6, color=color)
            else:
                ax.set_facecolor("lightgray")
            ax.set_xticks([])
            ax.set_yticks([])

    # Column headers (true class labels)
    for col_idx, tc in enumerate(all_classes_eps):
        axes[0][col_idx].set_xlabel(f"True:{tc}", fontsize=7)

    fig.tight_layout()
    fig.savefig("outputs/task2_full_grid.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task2_full_grid.png")


main()
