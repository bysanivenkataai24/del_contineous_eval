# Deep Learning Lab – CIFAR-10 Image Classification Using CNN

## 1. Introduction

This project is part of the Deep Learning Laboratory Continuous Evaluation.

The experiment introduces the Hugging Face Hub, dataset loading, model repositories and model cards. It also implements convolution and max pooling using NumPy and explores the effects of kernel size, stride and padding.

A basic Convolutional Neural Network (CNN) is developed using PyTorch to classify images from the CIFAR-10 dataset.

## 2. Objectives

1. Locate a public dataset and model repository and understand their documentation.
2. Implement single-channel convolution and max pooling using NumPy.
3. Predict output dimensions and understand kernel size, stride and padding.
4. Convert RGB images into tensors and distinguish training, validation and testing subsets.
5. Train and evaluate a basic CNN and interpret learning curves, confusion matrix and example predictions.

## 3. Technologies Used

- Python 3.12
- NumPy
- Matplotlib
- PyTorch
- Hugging Face Datasets
- Hugging Face Hub
- Pillow

## 4. Dataset Description

**Dataset:** CIFAR-10

CIFAR-10 is a public image dataset containing 60,000 colour images belonging to 10 different classes.

The images have a resolution of 32 × 32 pixels and contain three RGB channels.

### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

### Dataset Subsets Used

| Dataset | Number of Images |
|---|---:|
| Training | 10,000 |
| Validation | 2,000 |
| Testing | 2,000 |
| **Total** | **14,000** |

## 5. Experiments Performed

### Experiment 1: Hugging Face Hub

Explored the Hugging Face Hub to understand public datasets, pretrained model repositories and model cards.

- Dataset: CIFAR-10
- Model: ResNet-50

### Experiment 2: Convolution Using NumPy

Implemented a single-channel 2D convolution operation using NumPy.

The kernel was moved across the input matrix to calculate the convolution output.

### Experiment 3: Max Pooling Using NumPy

Implemented max pooling using a 2 × 2 kernel and stride 2 to reduce the spatial dimensions of the input matrix.

### Experiment 4: RGB Image to Tensor Conversion

Converted RGB images into PyTorch tensors.

The image format was changed from H × W × C to C × H × W, and pixel values were normalized.

The dataset was divided into training, validation and testing subsets.

### Experiment 5: CNN Image Classification

Developed a basic CNN using PyTorch.

The architecture consists of:

- Two convolution layers
- ReLU activation
- Two max pooling operations
- Fully connected layers
- Ten output classes

The CNN was trained for five epochs using the Adam optimizer and Cross Entropy Loss.

## 6. Results

The model was trained and evaluated successfully.

### Model Performance

| Metric | Accuracy |
|---|---:|
| Training Accuracy | 66.44% |
| Validation Accuracy | 58.30% |
| Testing Accuracy | 58.50% |

The model correctly classified 1,170 out of 2,000 test images.

### Generated Outputs

- CIFAR-10 sample image
- Convolution output
- Max pooling output
- Training and validation learning curves
- Confusion matrix
- Example image predictions

## 7. Project Files

- `cnn_part1.py` – Complete Python implementation.
- `cifar10_cnn.pth` – Saved trained CNN model.
- `requirements.txt` – Required Python libraries.
- `Figure_1.png`, `Figure_2.png`, `Figure_3.png`, `Figure_4.png` – Generated output figures.

## 8. Installation

Install the required libraries using:

```bash
python -m pip install numpy matplotlib torch datasets huggingface_hub pillow
```

## 9. Execution

Run the Python program using:

```bash
python cnn_part1.py
```

The program loads the CIFAR-10 dataset, performs preprocessing, trains the CNN, evaluates the model and generates graphical outputs.

## 10. Conclusion

The experiment successfully demonstrated the basic concepts of deep learning and convolutional neural networks.

Convolution and max pooling were implemented using NumPy. RGB images were converted into tensors, and the CIFAR-10 dataset was divided into training, validation and testing subsets.

A CNN model was trained and achieved a test accuracy of 58.5%.

The experiment helped in understanding image preprocessing, feature extraction, CNN architecture and model evaluation.

## 11. References

- https://huggingface.co/datasets
- https://huggingface.co/models
- https://huggingface.co/docs/datasets
- https://pytorch.org/tutorials/
- https://www.cs.toronto.edu/~kriz/cifar.html