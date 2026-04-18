from fastapi import FastAPI, UploadFile, File
import torch
import cv2
import numpy as np
import tempfile

from src.model import SimpleVideoCNN
from src.utils import get_device, MEAN, STD

app = FastAPI()

CLASSES = ["angry", "smile"]

device = get_device()

model = SimpleVideoCNN(num_classes=2)
model.load_state_dict(torch.load("outputs/models/best_video_model.pth", map_location=device))
model.to(device)
model.eval()


def preprocess_frame(frame):
    frame = cv2.resize(frame, (128, 128))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame = torch.tensor(frame).permute(2, 0, 1).float() / 255

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    frame = (frame - mean) / std

    return frame


@app.post("/predict")
async def predict_video(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)

    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = preprocess_frame(frame)
        frames.append(frame)

    cap.release()

    frames = frames[:8]

    if len(frames) == 0:
        return {"error": "no frames extracted"}

    video = torch.stack(frames)          # [T, C, H, W]
    video = video.unsqueeze(0).to(device)  # [1, T, C, H, W]

    with torch.no_grad():
        outputs = model(video)
        probs = torch.softmax(outputs, dim=1)[0]

    return {
        CLASSES[i]: float(probs[i])
        for i in range(len(CLASSES))
    }