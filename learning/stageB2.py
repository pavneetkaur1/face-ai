import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms
import matplotlib.pyplot as plt

# The CNN structure. It must match stageB1.py exactly.
model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)
model.load_state_dict(torch.load("digits_cnn.pth"))   # load the CNN's learned weights
model.eval()

img = Image.open("my_digit.png").convert("L")

# If the background is light, flip it so it's white-on-black like MNIST
if img.getpixel((0, 0)) > 128:
    img = ImageOps.invert(img)

img = ImageOps.autocontrast(img)    # make faint strokes bright white
img = img.resize((28, 28))

plt.imshow(img, cmap="gray")
plt.title("What the network sees")
plt.show()

tensor = transforms.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    probs = torch.softmax(model(tensor), dim=1)[0]

guess = probs.argmax().item()
print(f"CNN thinks it's a {guess} ({probs[guess] * 100:.1f}% sure)")