
# ============================================================
# DEEP LEARNING LAB
# CIFAR-10 IMAGE CLASSIFICATION USING CNN
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from datasets import load_dataset, load_dataset_builder
from torch.utils.data import DataLoader, TensorDataset
from huggingface_hub import HfApi


# ============================================================
# PART 1: HUGGING FACE HUB
# ============================================================

print("\n--- PART 1: HUGGING FACE ---")

builder = load_dataset_builder("uoft-cs/cifar10")

print("Dataset features:")
print(builder.info.features)

dataset = load_dataset("uoft-cs/cifar10")

print("Dataset information:")
print(dataset)

# Explore model repository
api = HfApi()

model = api.model_info("microsoft/resnet-50")

print("Model name:", model.id)
print("Model task:", model.pipeline_tag)
print("Model library:", model.library_name)


# ============================================================
# PART 2: NUMPY CONVOLUTION
# ============================================================

print("\n--- PART 2: CONVOLUTION ---")


def convolution(image, kernel, stride=1, padding=0):

    image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    h, w = image.shape
    kh, kw = kernel.shape

    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1

    output = np.zeros((oh, ow))

    for i in range(oh):
        for j in range(ow):

            region = image[
                i*stride:i*stride+kh,
                j*stride:j*stride+kw
            ]

            output[i, j] = np.sum(region * kernel)

    return output


image = np.array([
    [1, 2, 3, 0, 1],
    [4, 5, 6, 1, 2],
    [7, 8, 9, 2, 3],
    [1, 2, 3, 4, 5],
    [4, 5, 6, 7, 8]
])

kernel = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
])

conv_result = convolution(image, kernel)

print("Convolution result:")
print(conv_result)


# ============================================================
# PART 3: NUMPY MAX POOLING
# ============================================================

print("\n--- PART 3: MAX POOLING ---")


def max_pooling(image, kernel_size=2, stride=2):

    h, w = image.shape

    oh = (h - kernel_size) // stride + 1
    ow = (w - kernel_size) // stride + 1

    output = np.zeros((oh, ow))

    for i in range(oh):
        for j in range(ow):

            region = image[
                i*stride:i*stride+kernel_size,
                j*stride:j*stride+kernel_size
            ]

            output[i, j] = np.max(region)

    return output


pool_image = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 8, 3, 4],
    [2, 1, 5, 6]
])

pool_result = max_pooling(pool_image)

print("Max pooling result:")
print(pool_result)


# ============================================================
# PART 4: LOAD CIFAR-10 AND CONVERT RGB TO TENSORS
# ============================================================

print("\n--- PART 4: DATA PREPROCESSING ---")

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Take required subsets
train_data = dataset["train"].select(range(12000))
test_data = dataset["test"].select(range(2000))

# Separate training and validation
train_subset = train_data.select(range(10000))
val_subset = train_data.select(range(10000, 12000))


# Convert RGB images into NumPy arrays

def convert_images(data):

    images = []
    labels = []

    for sample in data:

        img = np.array(sample["img"].convert("RGB"))

        images.append(img)
        labels.append(sample["label"])

    return np.array(images), np.array(labels)


X_train, y_train = convert_images(train_subset)
X_val, y_val = convert_images(val_subset)
X_test, y_test = convert_images(test_data)


print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)
print("Testing images:", X_test.shape)


# Convert images into PyTorch tensors

def make_tensor(images, labels):

    images = torch.tensor(images, dtype=torch.float32)

    # Change NHWC to NCHW
    images = images.permute(0, 3, 1, 2)

    # Normalize pixel values
    images = images / 255.0

    # Standardize using CIFAR-10 channel statistics
    mean = torch.tensor(
        [0.4914, 0.4822, 0.4465]
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.2470, 0.2435, 0.2616]
    ).view(1, 3, 1, 1)

    images = (images - mean) / std

    labels = torch.tensor(labels, dtype=torch.long)

    return images, labels


train_x, train_y = make_tensor(X_train, y_train)
val_x, val_y = make_tensor(X_val, y_val)
test_x, test_y = make_tensor(X_test, y_test)


# Create DataLoaders

train_loader = DataLoader(
    TensorDataset(train_x, train_y),
    batch_size=128,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    TensorDataset(val_x, val_y),
    batch_size=128,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    TensorDataset(test_x, test_y),
    batch_size=128,
    shuffle=False,
    num_workers=0
)


# Display one RGB image

plt.imshow(X_train[0])
plt.title("Sample CIFAR-10 Image: " + class_names[y_train[0]])
plt.axis("off")
plt.show()


# ============================================================
# PART 5: BUILD CNN MODEL
# ============================================================

print("\n--- PART 5: CNN MODEL ---")


class CNN(nn.Module):

    def __init__(self):

        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.fc1 = nn.Linear(64 * 8 * 8, 128)

        self.fc2 = nn.Linear(128, 10)


    def forward(self, x):

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.relu(self.fc1(x))

        x = self.fc2(x)

        return x


# Select GPU or CPU

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(), lr=0.001
)


# ============================================================
# PART 6: TRAIN THE CNN
# ============================================================

print("\n--- TRAINING CNN ---")

epochs = 5

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []


for epoch in range(epochs):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()


    train_loss = running_loss / total
    train_accuracy = 100 * correct / total


    # Validation

    model.eval()

    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()


    val_loss = val_loss / total
    val_accuracy = 100 * correct / total


    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)


    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


# ============================================================
# PART 7: TEST THE MODEL
# ============================================================

print("\n--- TESTING MODEL ---")

model.eval()

correct = 0
total = 0

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())


test_accuracy = 100 * correct / total

print("Test Accuracy:", test_accuracy, "%")


# ============================================================
# PART 8: LEARNING CURVES
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.title("Learning Curve - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")

plt.title("Learning Curve - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# PART 9: CONFUSION MATRIX
# ============================================================

confusion_matrix = torch.bincount(
    torch.tensor(all_labels) * 10 +
    torch.tensor(all_predictions),
    minlength=100
).reshape(10, 10).numpy()


plt.figure(figsize=(9, 7))

plt.imshow(confusion_matrix)

plt.title("CIFAR-10 Confusion Matrix")

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(range(10), class_names, rotation=45)
plt.yticks(range(10), class_names)

plt.colorbar()

plt.tight_layout()
plt.show()


# ============================================================
# PART 10: EXAMPLE PREDICTIONS
# ============================================================

plt.figure(figsize=(12, 5))

model.eval()

with torch.no_grad():

    sample_images = test_x[:10].to(device)

    outputs = model(sample_images)

    _, predictions = torch.max(outputs, 1)

    predictions = predictions.cpu().numpy()


for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(X_test[i])

    actual = class_names[y_test[i]]
    predicted = class_names[predictions[i]]

    plt.title(
        "Actual: " + actual +
        "\nPredicted: " + predicted,
        fontsize=8
    )

    plt.axis("off")


plt.tight_layout()
plt.show()


# ============================================================
# SAVE MODEL
# ============================================================

torch.save(model.state_dict(), "cifar10_cnn.pth")

print("\nModel saved successfully!")
print("DEEP LEARNING LAB COMPLETED!")
