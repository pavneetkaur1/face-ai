import os
import time
import numpy as np
import torch
from torch import nn
from PIL import Image

FOLDER = "utkface/UTKFace"      # <-- CHANGE to the same folder you used in stageD1.py
IMG_SIZE = 64
EPOCHS = 15

# ---------- 1. LOAD EVERY IMAGE INTO MEMORY ----------
files = [f for f in os.listdir(FOLDER) if f.lower().endswith(".jpg")]
images, ages, genders = [], [], []

print("Loading images (this takes 1 to 3 minutes)...")
for f in files:
    parts = f.split("_")
    try:
        age = int(parts[0])
        gender = int(parts[1])
    except (ValueError, IndexError):
        continue
    if gender not in (0, 1):
        continue
    img = Image.open(os.path.join(FOLDER, f)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    images.append(torch.from_numpy(np.array(img)))
    ages.append(age)
    genders.append(gender)

X = torch.stack(images).permute(0, 3, 1, 2).contiguous()   # [N, 3, 64, 64]
ages = torch.tensor(ages, dtype=torch.float32)
genders = torch.tensor(genders, dtype=torch.float32)
print("Loaded", len(X), "faces")

# ---------- 2. SPLIT: 80% train, 20% test ----------
gen = torch.Generator().manual_seed(42)
perm = torch.randperm(len(X), generator=gen)
n_train = int(0.8 * len(X))
train_idx, test_idx = perm[:n_train], perm[n_train:]

def prepare(batch):
    x = batch.float() / 255.0        # 0..255 -> 0..1
    return (x - 0.5) / 0.5           # 0..1 -> -1..1

# ---------- 3. MODEL ----------
def block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

class AgeGenderNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(          # shared part
            block(3, 32),      # 64 -> 32
            block(32, 64),     # 32 -> 16
            block(64, 128),    # 16 -> 8
            block(128, 128),   # 8 -> 4
            nn.Flatten(),
            nn.Dropout(0.4),
        )
        self.gender_head = nn.Linear(128 * 4 * 4, 1)
        self.age_head = nn.Linear(128 * 4 * 4, 1)

    def forward(self, x):
        f = self.features(x)
        return self.gender_head(f).squeeze(1), self.age_head(f).squeeze(1)

model = AgeGenderNet()
bce = nn.BCEWithLogitsLoss()
l1 = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------- 4. TEST FUNCTION ----------
def evaluate(idxs):
    model.eval()
    correct, bce_total, l1_total = 0, 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(idxs), 256):
            idx = idxs[start:start + 256]
            g_logit, age_pred = model(prepare(X[idx]))
            correct += ((g_logit > 0).float() == genders[idx]).sum().item()
            bce_total += nn.functional.binary_cross_entropy_with_logits(
                g_logit, genders[idx], reduction="sum").item()
            l1_total += (age_pred - ages[idx] / 100).abs().sum().item()
    n = len(idxs)
    accuracy = correct / n * 100
    age_error_years = l1_total / n * 100
    val_loss = bce_total / n + 5 * l1_total / n
    return accuracy, age_error_years, val_loss

# ---------- 5. TRAIN ----------
best_val_loss = 999

for epoch in range(EPOCHS):
    start_time = time.time()
    model.train()
    order = train_idx[torch.randperm(len(train_idx))]
    total_loss = 0
    batches = 0

    for start in range(0, len(order), 64):
        idx = order[start:start + 64]
        x = prepare(X[idx])

        # randomly mirror half the faces (augmentation)
        flip = torch.rand(len(idx)) < 0.5
        x[flip] = torch.flip(x[flip], dims=[3])

        g_logit, age_pred = model(x)
        loss_gender = bce(g_logit, genders[idx])
        loss_age = l1(age_pred, ages[idx] / 100)     # age scaled to roughly 0..1
        loss = loss_gender + 5 * loss_age

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches += 1

    acc, mae, val_loss = evaluate(test_idx)
    print(f"Epoch {epoch + 1}/{EPOCHS}: loss = {total_loss / batches:.3f}, "
          f"gender accuracy = {acc:.1f}%, age error = {mae:.1f} years, "
          f"time = {time.time() - start_time:.0f}s")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "agegender_cnn.pth")

print("Saved best model to agegender_cnn.pth")

# ---------- 6. WHERE IS IT BAD? ----------
model.load_state_dict(torch.load("agegender_cnn.pth"))
model.eval()
preds = []
with torch.no_grad():
    for start in range(0, len(test_idx), 256):
        idx = test_idx[start:start + 256]
        preds.append(model(prepare(X[idx]))[1] * 100)
preds = torch.cat(preds)
true_ages = ages[test_idx]

print("\nAverage age error by true age group:")
for lo, hi in [(0, 10), (11, 20), (21, 30), (31, 45), (46, 60), (61, 120)]:
    mask = (true_ages >= lo) & (true_ages <= hi)
    if mask.sum() > 0:
        err = (preds[mask] - true_ages[mask]).abs().mean().item()
        print(f"  {lo:3d}-{hi:3d} years: off by {err:.1f} years  ({mask.sum().item()} test photos)")