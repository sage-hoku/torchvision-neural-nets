"""
task3_defenses.py
Evaluate image-space defenses against FGSM adversarial examples (epsilon=0.2).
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
from scipy.ndimage import gaussian_filter, median_filter
import cv2

torch.manual_seed(42)
os.makedirs("outputs", exist_ok=True)

WEIGHTS_PATH = "outputs/mnist_cnn.pt"
if not os.path.exists(WEIGHTS_PATH):
    print(
        f"ERROR: Model weights not found at '{WEIGHTS_PATH}'.\n"
        "Please run task1_fgsm.py first to train and save the model."
    )
    sys.exit(1)

from task1_fgsm import Net, fgsm_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIXED_EPSILON = 0.2
N_SAMPLES = 1000     # number of test samples to evaluate

# ---------------------------------------------------------------------------
# region Helpers
# Normalisation helpers  (MNIST mean/std)
# ---------------------------------------------------------------------------
MEAN = 0.1307
STD  = 0.3081

def unnormalize(img_tensor):
    """Convert normalised tensor → numpy float32 in [0,1]."""
    return np.clip(img_tensor.squeeze().cpu().detach().numpy() * STD + MEAN, 0, 1)

def normalize_np_to_tensor(img_np, device):
    """Convert numpy float32 [0,1] → normalised tensor ready for the model."""
    t = torch.from_numpy((img_np - MEAN) / STD).float()
    return t.unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)


# ---------------------------------------------------------------------------
# region Evaluation
# ---------------------------------------------------------------------------
def evaluate_defense(model, device, test_loader, epsilon, defense_fn=None, n_samples=N_SAMPLES):
    """
    Generate FGSM adversarial examples, optionally apply *defense_fn*, then classify.

    Parameters
    ----------
    model       : trained Net
    device      : torch.device
    test_loader : DataLoader (shuffle=False)
    epsilon     : float - FGSM perturbation magnitude
    defense_fn  : callable(img_np: np.ndarray) -> np.ndarray | None
                  If provided, applied to each adversarial image (float32 in [0,1])
                  before classification.
    n_samples   : int - how many samples to evaluate

    Returns
    -------
    clean_accuracy      : float
    adversarial_accuracy: float
    defended_accuracy   : float
    """
    clean_correct = 0
    adv_correct   = 0
    def_correct   = 0
    evaluated     = 0

    for data, labels in test_loader:
        if evaluated >= n_samples:
            break
        data, labels = data.to(device), labels.to(device)
        data.requires_grad = True

        # --- clean accuracy ---
        with torch.no_grad():
            clean_out  = model(data)
        clean_pred = clean_out.max(1)[1]

        # --- generate adversarial examples ---
        # need gradients, so re-run with grad
        output = model(data)
        loss   = F.nll_loss(output, labels)
        model.zero_grad()
        loss.backward()
        data_grad = data.grad.data
        adv_data  = fgsm_attack(data, epsilon, data_grad)

        with torch.no_grad():
            adv_out  = model(adv_data)
        adv_pred = adv_out.max(1)[1]

        for i in range(len(labels)):
            if evaluated >= n_samples:
                break
            evaluated += 1
            lbl = labels[i].item()

            if clean_pred[i].item() == lbl:
                clean_correct += 1
            if adv_pred[i].item() == lbl:
                adv_correct += 1

            # --- apply defense ---
            if defense_fn is not None:
                adv_np    = unnormalize(adv_data[i])
                def_np    = defense_fn(adv_np)
                def_np    = np.clip(def_np, 0, 1)
                def_tensor = normalize_np_to_tensor(def_np, device)
                with torch.no_grad():
                    def_out  = model(def_tensor)
                def_pred = def_out.max(1)[1].item()
            else:
                def_pred = adv_pred[i].item()

            if def_pred == lbl:
                def_correct += 1

    denom = min(n_samples, evaluated)
    return clean_correct / denom, adv_correct / denom, def_correct / denom


# ---------------------------------------------------------------------------
# region Defense Fxns
# ---------------------------------------------------------------------------
def make_gaussian_blur(sigma):
    def fn(img_np):
        return gaussian_filter(img_np, sigma=sigma)
    fn.__name__ = f"GaussianBlur(σ={sigma})"
    return fn

def make_median_filter(size):
    def fn(img_np):
        return median_filter(img_np, size=size)
    fn.__name__ = f"MedianFilter({size}×{size})"
    return fn

def nlm_denoise(img_np):
    """Non-Local Means via OpenCV (h=0.08)."""
    img_u8 = (img_np * 255).astype(np.uint8)
    denoised = cv2.fastNlMeansDenoising(img_u8, h=0.08 * 255, templateWindowSize=7, searchWindowSize=21)
    return denoised.astype(np.float32) / 255.0
nlm_denoise.__name__ = "NLM(h=0.08)"

def bilateral_filter(img_np):
    """Bilateral filter with default parameters."""
    img_u8 = (img_np * 255).astype(np.uint8)
    filtered = cv2.bilateralFilter(img_u8, d=9, sigmaColor=75, sigmaSpace=75)
    return filtered.astype(np.float32) / 255.0
bilateral_filter.__name__ = "BilateralFilter"

def make_gaussian_noise(sigma):
    def fn(img_np):
        noise = np.random.normal(0, sigma, img_np.shape).astype(np.float32)
        return np.clip(img_np + noise, 0, 1)
    fn.__name__ = f"GaussianNoise(σ={sigma})"
    return fn


# ---------------------------------------------------------------------------
# region Main
# ---------------------------------------------------------------------------
def main():
    model = Net().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    # -----------------------------------------------------------------------
    # region Part A
    # Denoising Defenses
    # -----------------------------------------------------------------------
    denoising_defenses = [
        make_gaussian_blur(0.5),
        make_gaussian_blur(1.0),
        make_gaussian_blur(2.0),
        make_median_filter(3),
        make_median_filter(5),
        nlm_denoise,
        bilateral_filter,
    ]

    print("=== Part A: Denoising Defenses ===")
    clean_acc_ref, adv_acc_ref, _ = evaluate_defense(
        model, device, test_loader, FIXED_EPSILON, defense_fn=None, n_samples=N_SAMPLES
    )
    print(f"  Clean accuracy   : {clean_acc_ref * 100:.2f} %")
    print(f"  Adversarial acc  : {adv_acc_ref  * 100:.2f} % (no defense)")

    part_a_labels  = []
    part_a_acc     = []

    for dfn in denoising_defenses:
        _, _, def_acc = evaluate_defense(
            model, device, test_loader, FIXED_EPSILON, defense_fn=dfn, n_samples=N_SAMPLES
        )
        part_a_labels.append(dfn.__name__)
        part_a_acc.append(def_acc * 100)
        print(f"  {dfn.__name__:35s}: {def_acc * 100:.2f} %")

    # Figure A: bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(part_a_labels)), part_a_acc, color="steelblue", alpha=0.8)
    ax.set_xticks(range(len(part_a_labels)))
    ax.set_xticklabels(part_a_labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Defended Accuracy (%)", fontsize=11)
    ax.set_title(f"Part A: Denoising Defenses (ε={FIXED_EPSILON})", fontsize=12)
    ax.axhline(adv_acc_ref * 100,  color="red",   linestyle="--", label=f"Adversarial baseline ({adv_acc_ref*100:.1f}%)")
    ax.axhline(clean_acc_ref * 100, color="green", linestyle="--", label=f"Clean accuracy ({clean_acc_ref*100:.1f}%)")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig("outputs/task3_denoising_defenses.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task3_denoising_defenses.png")

    # -----------------------------------------------------------------------
    # region Part B
    # Additive Gaussian noise defense
    # -----------------------------------------------------------------------
    noise_sigmas = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    part_b_acc   = []

    print("\n=== Part B: Additive Gaussian Noise Defense ===")
    for sigma in noise_sigmas:
        noise_fn = make_gaussian_noise(sigma)
        _, _, def_acc = evaluate_defense(
            model, device, test_loader, FIXED_EPSILON, defense_fn=noise_fn, n_samples=N_SAMPLES
        )
        part_b_acc.append(def_acc * 100)
        print(f"  σ={sigma:.2f}: {def_acc * 100:.2f} %")

    # Figure B: line plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(noise_sigmas, part_b_acc, "o-", linewidth=2, color="purple")
    ax.axhline(adv_acc_ref  * 100, color="red",   linestyle="--", label=f"Adversarial baseline ({adv_acc_ref*100:.1f}%)")
    ax.axhline(clean_acc_ref * 100, color="green", linestyle="--", label=f"Clean accuracy ({clean_acc_ref*100:.1f}%)")
    ax.set_xlabel("Added Noise σ", fontsize=11)
    ax.set_ylabel("Defended Accuracy (%)", fontsize=11)
    ax.set_title(f"Part B: Additive Gaussian Noise Defense (ε={FIXED_EPSILON})", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig("outputs/task3_noise_defense.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task3_noise_defense.png")

    # -----------------------------------------------------------------------
    # region Figure C
    # Visual comparison strip for a single example
    # -----------------------------------------------------------------------
    print("\nBuilding visual comparison strip …")

    all_defenses_named = [("Clean", None)] + \
                         [("Adversarial", None)] + \
                         [(dfn.__name__, dfn) for dfn in denoising_defenses]

    # Grab one sample that the model classifies correctly
    sample_data, sample_label = None, None
    for data, labels in test_loader:
        data, labels = data.to(device), labels.to(device)
        data.requires_grad = True
        output = model(data)
        preds  = output.max(1)[1]
        for i in range(len(labels)):
            if preds[i].item() == labels[i].item():
                sample_data  = data[i:i+1].detach().clone()
                sample_label = labels[i].item()
                break
        if sample_data is not None:
            break

    # Generate adversarial version
    sample_data.requires_grad_(True)
    out  = model(sample_data)
    loss = F.nll_loss(out, torch.tensor([sample_label]).to(device))
    model.zero_grad()
    loss.backward()
    adv_sample = fgsm_attack(sample_data, FIXED_EPSILON, sample_data.grad.data)

    clean_np = unnormalize(sample_data)
    adv_np   = unnormalize(adv_sample)

    n_panels = 2 + len(denoising_defenses)
    fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 2.0, 2.8))

    def get_pred(img_np):
        t = normalize_np_to_tensor(img_np, device)
        with torch.no_grad():
            p = model(t).max(1)[1].item()
        return p

    panels = [("Clean",       clean_np),
              ("Adversarial", adv_np)] + \
             [(dfn.__name__, np.clip(dfn(adv_np), 0, 1)) for dfn in denoising_defenses]

    for ax, (title, img_np) in zip(axes, panels):
        pred  = get_pred(img_np)
        color = "green" if pred == sample_label else "red"
        ax.imshow(img_np, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title}\nPred:{pred}", fontsize=7, color=color)
        ax.axis("off")

    fig.suptitle(f"Defense Visual Comparison  (true label={sample_label})", fontsize=10)
    fig.tight_layout()
    fig.savefig("outputs/task3_visual_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved outputs/task3_visual_comparison.png")


main()
