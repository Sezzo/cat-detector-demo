# serve_model.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
from PIL import Image
import torch
from torch import nn, amp
from torchvision import models, transforms
import json
from pathlib import Path

app = FastAPI()

# CORS erlauben, damit HTML auf localhost zugreifen darf
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = (DEVICE == "cuda")
ARTIFACTS = Path("artifacts")

# Klassen laden
classes = json.loads((ARTIFACTS / "classes.json").read_text())

# Modell rekonstruieren
model = models.resnet18(weights=None)
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(in_features, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, len(classes))
)
ckpt = torch.load(ARTIFACTS / "model.pt", map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE).eval()

# Gleiche Preprocessing-Pipeline wie im Training
tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        x = tf(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():  # <---- HIER NEU
            with amp.autocast(device_type="cuda", enabled=(USE_CUDA and torch.cuda.is_available())):
                logits = model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().detach().numpy().tolist()

        idx = int(torch.argmax(torch.tensor(probs)))
        label = classes[idx]
        confidence = float(probs[idx])

        debug = {
            "model": "ResNet18",
            "device": DEVICE,
            "use_cuda": USE_CUDA,
            "classes": classes,
            "raw_probs": {c: round(float(p), 4) for c, p in zip(classes, probs)}
        }

        print(f"[DEBUG] label={label} confidence={confidence:.3f}")
        return {"label": label, "confidence": confidence, "debug": debug}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}