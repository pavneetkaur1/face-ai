import cv2
import numpy as np
import torch
from torch import nn

emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

# ---------- MODEL 1: emotion (same structure as stageC2.py) ----------
emotion_model = nn.Sequential(
    block(1, 32),
    block(32, 64),
    block(64, 128),
    nn.Flatten(),
    nn.Dropout(0.5),
    nn.Linear(128 * 6 * 6, 7),
)
emotion_model.load_state_dict(torch.load("emotion_cnn.pth"))
emotion_model.eval()

# ---------- MODEL 2: age + gender (same structure as stageD2.py) ----------
class AgeGenderNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 128),
            nn.Flatten(),
            nn.Dropout(0.4),
        )
        self.gender_head = nn.Linear(128 * 4 * 4, 1)
        self.age_head = nn.Linear(128 * 4 * 4, 1)

    def forward(self, x):
        f = self.features(x)
        return self.gender_head(f).squeeze(1), self.age_head(f).squeeze(1)

age_gender_model = AgeGenderNet()
age_gender_model.load_state_dict(torch.load("agegender_cnn.pth"))
age_gender_model.eval()

# ---------- CAMERA + FACE DETECTOR ----------
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
cap = cv2.VideoCapture(0)

# memory for smoothing (applied to the biggest face only)
smooth_age = None
smooth_female = None
smooth_emotion = None
ALPHA = 0.2     # lower = calmer but slower to react

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

    if len(faces) == 0:
        smooth_age = smooth_female = smooth_emotion = None

    # which face is the biggest?
    biggest = -1
    if len(faces) > 0:
        biggest = max(range(len(faces)), key=lambda i: faces[i][2] * faces[i][3])

    for i, (x, y, w, h) in enumerate(faces):
        # ----- input for the emotion model: grayscale 48x48 -----
        e_face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
        e_tensor = torch.from_numpy(e_face).float() / 255.0
        e_tensor = ((e_tensor - 0.5) / 0.5).unsqueeze(0).unsqueeze(0)

        # ----- input for the age/gender model: COLOR (RGB) 64x64 -----
        c_face = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        c_face = cv2.resize(c_face, (64, 64))
        a_tensor = torch.from_numpy(c_face).float().permute(2, 0, 1) / 255.0
        a_tensor = ((a_tensor - 0.5) / 0.5).unsqueeze(0)

        # ----- ask both models -----
        with torch.no_grad():
            e_probs = torch.softmax(emotion_model(e_tensor), dim=1)[0].numpy()
            g_logit, age_pred = age_gender_model(a_tensor)
        p_female = torch.sigmoid(g_logit).item()
        age = age_pred.item() * 100

        # ----- smooth the biggest face -----
        if i == biggest:
            if smooth_age is None:
                smooth_age, smooth_female, smooth_emotion = age, p_female, e_probs
            else:
                smooth_age = (1 - ALPHA) * smooth_age + ALPHA * age
                smooth_female = (1 - ALPHA) * smooth_female + ALPHA * p_female
                smooth_emotion = (1 - ALPHA) * smooth_emotion + ALPHA * e_probs
            age, p_female, e_probs = smooth_age, smooth_female, smooth_emotion

        # ----- build the labels -----
        gender = "Female" if p_female > 0.5 else "Male"
        gender_conf = max(p_female, 1 - p_female)
        emotion = emotions[int(np.argmax(e_probs))]
        line1 = f"{gender} ({gender_conf * 100:.0f}%), ~{max(age, 1):.0f} yrs"
        line2 = emotion

        top = max(y, 45)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, line1, (x, top - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(frame, line2, (x, top - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow("My Face AI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()