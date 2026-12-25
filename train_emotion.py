import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- DATA ----------
# Training images get random flips/shifts/tilts so the model sees variety
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),   # squeeze values from 0..1 into -1..1
])
# Test images are left untouched, so the score is honest
test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

train_data = datasets.ImageFolder("fer2013/train", transform=train_transform)
test_data = datasets.ImageFolder("fer2013/test", transform=test_transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

classes = train_data.classes
print("Classes:", classes)

# ---------- MODEL ----------
def block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

model = nn.Sequential(
    block(1, 32),      # 48x48 -> 24x24
    block(32, 64),     # 24x24 -> 12x12
    block(64, 128),    # 12x12 -> 6x6
    nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(128 * 6 * 6, 7),   # 7 emotions
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------- TRAIN ----------
best_accuracy = 0

for epoch in range(15):
    start = time.time()
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        loss = loss_fn(model(images), labels)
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
    print(f"Epoch {epoch + 1}/15: loss = {total_loss / len(train_loader):.3f}, "
          f"test accuracy = {accuracy:.1f}%, time = {time.time() - start:.0f}s")

    if accuracy > best_accuracy:          # keep only the best version
        best_accuracy = accuracy
        torch.save(model.state_dict(), "emotion_cnn.pth")

print(f"Best accuracy: {best_accuracy:.1f}%  (saved to emotion_cnn.pth)")

# ---------- PER-EMOTION REPORT ----------
model.load_state_dict(torch.load("emotion_cnn.pth"))
model.eval()
right = [0] * 7
total = [0] * 7
with torch.no_grad():
    for images, labels in test_loader:
        guesses = model(images).argmax(dim=1)
        for g, l in zip(guesses, labels):
            total[l] += 1
            right[l] += int(g == l)

print("\nAccuracy per emotion:")
for i, name in enumerate(classes):
    print(f"  {name:10s} {right[i] / total[i] * 100:.1f}%")