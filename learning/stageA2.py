import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- 1. DATA ----------
train_data = datasets.MNIST(root="data", train=True, download=True,
                            transform=transforms.ToTensor())
test_data = datasets.MNIST(root="data", train=False, download=True,
                           transform=transforms.ToTensor())

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

# ---------- 2. MODEL ----------
model = nn.Sequential(
    nn.Flatten(),          # turn the 28x28 grid into one line of 784 numbers
    nn.Linear(784, 128),   # layer 1: 784 numbers in, 128 out
    nn.ReLU(),
    nn.Linear(128, 10),    # layer 2: 128 in, 10 scores out (one per digit)
)

# ---------- 3. HOW TO LEARN ----------
loss_fn = nn.CrossEntropyLoss()                      # measures how wrong a guess is
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)   # nudges the weights

# ---------- 4. TRAINING LOOP ----------
for epoch in range(5):
    total_loss = 0

    for images, labels in train_loader:
        predictions = model(images)            # guess
        loss = loss_fn(predictions, labels)    # how wrong?

        optimizer.zero_grad()                  # clear old nudges
        loss.backward()                        # work out which weights caused the error
        optimizer.step()                       # nudge the weights

        total_loss += loss.item()

    # ---------- 5. TEST on images it has NEVER seen ----------
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images)
            correct += (predictions.argmax(dim=1) == labels).sum().item()

    accuracy = correct / len(test_data) * 100
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}: loss = {avg_loss:.4f}, accuracy = {accuracy:.2f}%")

torch.save(model.state_dict(), "digits.pth")
print("Saved your trained AI to digits.pth")