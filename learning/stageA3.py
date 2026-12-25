import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms
import matplotlib.pyplot as plt

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
model.load_state_dict(torch.load("digits.pth"))
model.eval()

img = Image.open("my_digit.png").convert("L")

# If the background is light, flip it so it's white-on-black like MNIST
if img.getpixel((0, 0)) > 128:
    img = ImageOps.invert(img)

img = ImageOps.autocontrast(img)
img = img.resize((28, 28))

plt.imshow(img, cmap="gray")      # show what the AI actually sees
plt.title("What the network sees")
plt.show()

tensor = transforms.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    probs = torch.softmax(model(tensor), dim=1)[0]

guess = probs.argmax().item()
print(f"I think it's a {guess} ({probs[guess] * 100:.1f}% sure)")