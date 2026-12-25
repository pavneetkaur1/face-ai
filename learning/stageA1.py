import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Download the MNIST dataset: 60,000 photos of handwritten digits 0-9
data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor(),
)

print("Number of images:", len(data))

image, label = data[0]       # take the first image and its label
print("Image shape:", image.shape)
print("Label (the correct answer):", label)

# Show the first 10 images
for i in range(10):
    img, lab = data[i]
    plt.subplot(2, 5, i + 1)
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(f"Label: {lab}")
    plt.axis("off")
plt.show()