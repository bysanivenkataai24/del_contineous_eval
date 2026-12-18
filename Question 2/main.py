"""
QUESTION 2: CNNs, Residual Connections, Transfer Learning and Explainability
Dataset: CIFAR-10 (subset) and Fashion-MNIST
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from pathlib import Path


# ---------------- SETTINGS ----------------

torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 3
BATCH = 64
SIZE = 96

CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# ---------------- DATASET AND AUGMENTATION ----------------

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

test_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


train_data = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=train_tf
)

test_data = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=test_tf
)

train_indices = np.random.choice(
    len(train_data), 1000, replace=False
)

test_indices = np.random.choice(
    len(test_data), 200, replace=False
)

train_set = Subset(train_data, train_indices.tolist())
test_set = Subset(test_data, test_indices.tolist())

train_loader = DataLoader(
    train_set,
    batch_size=BATCH,
    shuffle=True
)

test_loader = DataLoader(
    test_set,
    batch_size=BATCH,
    shuffle=False
)

print("Training samples:", len(train_set))
print("Testing samples:", len(test_set))


# ---------------- PLAIN AND RESIDUAL CNN ----------------

class Block(nn.Module):

    def __init__(self, cin, cout, stride, residual):
        super().__init__()

        self.residual = residual

        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride, 1, bias=False
        )

        self.bn1 = nn.BatchNorm2d(cout)

        self.conv2 = nn.Conv2d(
            cout, cout, 3, 1, 1, bias=False
        )

        self.bn2 = nn.BatchNorm2d(cout)

        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    cin, cout, 1, stride, bias=False
                ),
                nn.BatchNorm2d(cout)
            )

    def forward(self, x):

        out = F.relu(self.bn1(self.conv1(x)))

        out = self.bn2(self.conv2(out))

        if self.residual:
            out = out + self.shortcut(x)

        return F.relu(out)


class CNN(nn.Module):

    def __init__(self, residual):
        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(
                3, 32, 3, padding=1, bias=False
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            Block(32, 32, 1, residual),
            Block(32, 64, 2, residual),
            Block(64, 128, 2, residual),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),

            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)


# ---------------- PRETRAINED MOBILENETV3 ----------------

def make_mobilenet(partial):

    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(
        weights=weights
    )

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        10
    )

    # Freeze pretrained feature extractor

    for p in model.features.parameters():
        p.requires_grad = False

    # Partial fine-tuning of the last feature block

    if partial:
        for p in model.features[-1].parameters():
            p.requires_grad = True

    return model


# ---------------- TRAINING AND TESTING ----------------

def run(model, loader, opt=None):

    training = opt is not None

    model.train(training)

    # Keep frozen MobileNet feature layers in evaluation mode.
    # During partial fine-tuning, train only its last feature block.

    if training and hasattr(model, "features"):

        model.features.eval()

        if any(
            p.requires_grad
            for p in model.features[-1].parameters()
        ):
            model.features[-1].train()

        model.classifier.train()

    correct = 0

    for x, y in loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.set_grad_enabled(training):

            out = model(x)

            loss = F.cross_entropy(out, y)

        if training:

            opt.zero_grad()

            loss.backward()

            opt.step()

        correct += (
            (out.argmax(1) == y).sum().item()
        )

    accuracy = 100 * correct / len(loader.dataset)

    return accuracy


def train(model, name, lr):

    model.to(DEVICE)

    optimizer = torch.optim.Adam(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=lr
    )

    history = []

    print(f"\nTraining {name} on {DEVICE}")

    for epoch in range(EPOCHS):

        train_acc = run(
            model,
            train_loader,
            optimizer
        )

        test_acc = run(
            model,
            test_loader
        )

        history.append(test_acc)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Accuracy: {train_acc:.2f}% | "
            f"Test Accuracy: {test_acc:.2f}%"
        )

    torch.save(
        model.state_dict(),
        MODEL_DIR / f"{name.replace(' ', '_').lower()}.pth"
    )

    return history


# ---------------- FEATURE MAPS AND GRAD-CAM ----------------

def show_feature_maps_and_gradcam(model, image):

    model.eval()

    layer = model.features[-1]

    store = {}

    def hook(module, inp, out):

        store["act"] = out

        out.register_hook(
            lambda grad: store.update(grad=grad)
        )

    handle = layer.register_forward_hook(hook)

    x = image.unsqueeze(0).to(DEVICE)

    out = model(x)

    predicted_class = out.argmax(1).item()

    out[0, predicted_class].backward()

    handle.remove()

    act = store["act"].detach()
    grad = store["grad"].detach()

    # FEATURE MAP VISUALIZATION

    fig, axes = plt.subplots(
        4, 4, figsize=(8, 8)
    )

    for i, ax in enumerate(axes.flat):

        ax.imshow(
            act[0, i].cpu(),
            cmap="viridis"
        )

        ax.axis("off")

    plt.suptitle("Feature Maps - MobileNetV3")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_maps.png",
        dpi=120
    )

    plt.close()

    # GRAD-CAM

    weights = grad.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = F.relu(
        (weights * act).sum(1, keepdim=True)
    )

    cam = F.interpolate(
        cam,
        size=(SIZE, SIZE),
        mode="bilinear",
        align_corners=False
    )[0, 0].cpu().numpy()

    cam = (
        cam - cam.min()
    ) / (
        cam.max() - cam.min() + 1e-8
    )

    # Convert normalized image back to RGB

    img = image.permute(1, 2, 0).numpy()

    img = np.clip(
        img * np.array(STD) + np.array(MEAN),
        0,
        1
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(8, 4)
    )

    axes[0].imshow(img)
    axes[0].set_title("Original Image")

    axes[1].imshow(img)

    axes[1].imshow(
        cam,
        cmap="jet",
        alpha=0.45
    )

    axes[1].set_title(
        f"Grad-CAM: {CLASSES[predicted_class]}"
    )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "gradcam.png",
        dpi=120
    )

    plt.close()


# ---------------- MAIN PROGRAM ----------------

if __name__ == "__main__":

    results = {}

    # 1. PLAIN CNN

    results["Plain CNN"] = train(
        CNN(residual=False),
        "Plain CNN",
        1e-3
    )

    # 2. RESIDUAL CNN

    results["Residual CNN"] = train(
        CNN(residual=True),
        "Residual CNN",
        1e-3
    )

    # 3. FROZEN FEATURE EXTRACTION

    frozen = make_mobilenet(partial=False)

    results["MobileNet Frozen"] = train(
        frozen,
        "MobileNet Frozen",
        1e-3
    )

    # 4. PARTIAL FINE-TUNING

    partial = make_mobilenet(partial=True)

    results["MobileNet Partial FT"] = train(
        partial,
        "MobileNet Partial FT",
        1e-4
    )

    # MODEL COMPARISON GRAPH

    plt.figure(figsize=(10, 5))

    for name, history in results.items():

        plt.plot(
            range(1, EPOCHS + 1),
            history,
            marker="o",
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")

    plt.title(
        "Plain CNN, Residual CNN and Transfer Learning Comparison"
    )

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "comparison.png",
        dpi=120
    )

    plt.close()

    # FEATURE MAPS AND GRAD-CAM

    show_feature_maps_and_gradcam(
        partial,
        test_set[0][0]
    )

    # FINAL RESULTS

    print("\nFINAL TEST ACCURACY")

    for name, history in results.items():

        print(
            f"{name}: {history[-1]:.2f}%"
        )

    print("\nPROGRAM COMPLETED SUCCESSFULLY")

    print("Saved visualizations:")

    print("outputs/comparison.png")
    print("outputs/feature_maps.png")
    print("outputs/gradcam.png")

    print("\nSaved models in models/ folder")