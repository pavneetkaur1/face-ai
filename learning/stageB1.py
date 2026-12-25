import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- DATA ----------
# For training, we randomly shift and tilt images a little ("augmentation").
# This forces the network to learn the digit itself, not its exact position.
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
])

train_data = datasets.MNIST(root="data", train=True, download=True,
                            transform=train_transform)
test_data = datasets.MNIST(root="data", train=False, download=True,
                           transform=transforms.ToTensor())

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

# ---------- MODEL: a CNN ----------
model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),    # 16 filters of size 3x3
    nn.ReLU(),
    nn.MaxPool2d(2),                               # 28x28 -> 14x14

    nn.Conv2d(16, 32, kernel_size=3, padding=1),   # 32 filters
    nn.ReLU(),
    nn.MaxPool2d(2),                               # 14x14 -> 7x7

    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------- TRAIN (same loop as before!) ----------
for epoch in range(5):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        predictions = model(images)
        loss = loss_fn(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()

    accuracy = correct / len(test_data) * 100
    print(f"Epoch {epoch + 1}: loss = {total_loss / len(train_loader):.4f}, accuracy = {accuracy:.2f}%")

torch.save(model.state_dict(), "digits_cnn.pth")
print("Saved to digits_cnn.pth")