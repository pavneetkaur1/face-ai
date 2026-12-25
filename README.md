# Face AI: age, gender and emotion from a webcam

A real-time program that finds faces in a webcam feed and estimates **gender, approximate age, and facial expression**. Both neural networks were **trained from scratch** with PyTorch (no pre-trained models), as a learning project.

![demo](screenshots/demo.png)

## How it works

```
Webcam frame → Haar cascade finds faces → crop each face
    ├─ grayscale 48×48 → Emotion CNN      → 7 emotion scores
    └─ colour 64×64    → Age/Gender CNN   → gender (classification) + age (regression)
```

- **Emotion model:** a 3-block CNN trained on FER-2013 (about 28,700 training images, 7 classes).
- **Age/gender model:** one shared CNN with two output heads, trained on UTKFace (23,708 images). Gender uses binary cross-entropy and age uses L1 loss, summed so both tasks train together.
- Live predictions for the largest face are smoothed with an exponential moving average to reduce flicker.

## Results (held-out test data)

**Emotion:** 58.3% overall accuracy (random guessing is 14%; human agreement on this dataset is about 65%).

| Emotion | Accuracy |
|---|---|
| happy | 83.0% |
| surprise | 64.1% |
| neutral | 63.1% |
| sad | 52.6% |
| angry | 43.0% |
| fear | 31.4% |
| disgust | 9.0% |

**Gender:** about 91% accuracy. **Age:** about 7 years mean absolute error.

| True age | Mean error |
|---|---|
| 0 to 10 | 5.9 years |
| 11 to 20 | 7.8 years |
| 21 to 30 | 5.2 years |
| 31 to 45 | 5.9 years |
| 46 to 60 | 9.5 years |
| 61+ | 15.4 years |

## What went wrong, and what I learned

- **Class imbalance:** "disgust" has only 436 training images (versus 7,215 for "happy"), so the model almost never predicts it (9% accuracy).
- **Regression to the mean:** the age model pulls uncertain guesses toward the middle, so older faces are guessed too young. Error is largest where training data is thinnest.
- **Domain shift:** webcam faces differ from the datasets in lighting, angle and camera quality, so live accuracy is lower than the test numbers.
- **Preprocessing must match training:** the two models need different inputs (grayscale versus RGB), and OpenCV frames are BGR, which has to be converted.

## Run it

Requires Python 3.10+ and a webcam.

```
git clone https://github.com/pavneetkaur1/face-ai.git
cd face-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Press `q` to quit. The trained weights (`emotion_cnn.pth`, `agegender_cnn.pth`) are included.

## Train it yourself

1. Download [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) into `fer2013/train` and `fer2013/test`, then run `python train_emotion.py`.
2. Download UTKFace from Kaggle into `utkface/UTKFace`, then run `python train_age_gender.py`.

Both take roughly 45 minutes on a laptop CPU.

## Project structure

```
app.py                 live webcam program
train_emotion.py       trains the emotion CNN
train_age_gender.py    trains the two-headed age/gender CNN
learning/              step-by-step scripts: MNIST digits, then CNNs, then faces
```

## Limitations and ethics

- Predictions are **guesses from appearance**. Age is often off by several years, and gender here is a binary label as assigned by dataset annotators, so it will be wrong for many real people.
- "Emotion" means **facial expression**, not inner feelings.
- Models may perform worse for groups under-represented in the datasets.
- Everything runs locally. No images are saved or sent anywhere.
- The datasets are not included. The models were trained on data released for research and non-commercial use, so **these weights are for education and research only**. Check each dataset's terms before any other use.

Built by Pavneet Kaur.