import random
import matplotlib.pyplot as plt
from torchvision import datasets

data = datasets.ImageFolder("fer2013/train")

print("Classes:", data.classes)
print("Total training images:", len(data))

for i, name in enumerate(data.classes):
    count = sum(1 for _, label in data.samples if label == i)
    print(f"{name:10s} {count}")

plt.figure(figsize=(12, 5))
for i, idx in enumerate(random.sample(range(len(data)), 14)):
    img, label = data[idx]
    plt.subplot(2, 7, i + 1)
    plt.imshow(img, cmap="gray")
    plt.title(data.classes[label])
    plt.axis("off")
plt.show()