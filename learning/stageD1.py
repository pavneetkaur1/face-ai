import os
import random
import matplotlib.pyplot as plt
from PIL import Image

folder = "utkface/UTKFace"
files = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
print("Total files:", len(files))

ages, genders, good = [], [], []
for f in files:
    parts = f.split("_")
    try:
        age = int(parts[0])
        gender = int(parts[1])
    except (ValueError, IndexError):
        continue                  # a few files have broken names: skip them
    if gender not in (0, 1):
        continue
    ages.append(age)
    genders.append(gender)
    good.append(f)

print("Usable files:", len(good))
print("Male (0):", genders.count(0), "  Female (1):", genders.count(1))
print("Youngest:", min(ages), "  Oldest:", max(ages))

# 10 random photos with their labels
plt.figure(figsize=(12, 6))
for i, idx in enumerate(random.sample(range(len(good)), 10)):
    img = Image.open(os.path.join(folder, good[idx]))
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.title(f"age {ages[idx]}, {'male' if genders[idx] == 0 else 'female'}")
    plt.axis("off")
plt.show()

# How are the ages spread out?
plt.hist(ages, bins=40)
plt.xlabel("age")
plt.ylabel("number of photos")
plt.title("Age distribution")
plt.show()