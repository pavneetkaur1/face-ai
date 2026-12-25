import cv2
import torch
from torch import nn

classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ---------- the SAME model structure as stageC2.py ----------
def block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

model = nn.Sequential(
    block(1, 32),
    block(32, 64),
    block(64, 128),
    nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(128 * 6 * 6, 7),
)
model.load_state_dict(torch.load("emotion_cnn.pth"))   # your trained brain
model.eval()

# ---------- face detector from step 3 ----------
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        # 1. crop the face and shrink it to 48x48
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (48, 48))

        # 2. same preprocessing as training: 0..255 -> 0..1 -> -1..1
        tensor = torch.from_numpy(face).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0).unsqueeze(0)    # shape [1, 1, 48, 48]

        # 3. ask the model
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]

        best = probs.argmax().item()
        label = f"{classes[best]} {probs[best] * 100:.0f}%"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # show all 7 scores in the top-left corner
        for i, name in enumerate(classes):
            cv2.putText(frame, f"{name}: {probs[i] * 100:.0f}%", (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

    cv2.imshow("My Emotion AI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()