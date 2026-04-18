from fastapi import FastAPI, UploadFile, File
import torch
from PIL import Image
import io
import numpy as np

from src.model import SimpleCNN
from src.utils import get_device, MEAN, STD

app = FastAPI()

CLASSES = ["airplane", "ship", "truck"]

device = get_device()

model = SimpleCNN(num_classes=3)
model.load_state_dict(torch.load("outputs/models/best_cnn_model.pth", map_location=device))
model.to(device)
model.eval()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = image.resize((128, 128))
    image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    image = (image - mean) / std

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)[0]

    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}