# ==============================================================================
# BILDKLASSIFIZIERUNGS-WEBSERVER (API)
# ==============================================================================
# Dieser Server erlaubt es Bildern über eine Website/API klassifizieren zu lassen.
# Starte mit: uvicorn serve_model:app --reload --host 0.0.0.0 --port 8000
# ==============================================================================

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms
import json
from pathlib import Path

# ==============================================================================
# SCHRITT 1: FASTAPI APP ERSTELLEN
# ==============================================================================
"""
FastAPI ist ein moderner Python-Web-Framework.
Es erlaubt uns einfach eine API zu bauen, die Bilder akzeptiert und Vorhersagen macht.
"""

app = FastAPI(
    title="Bildklassifizierungs-API",
    description="Klassifiziert Bilder mit einem trainierten Deep Learning Modell",
    version="1.0"
)

# Erlaubt dass externe Websites (z.B. von http://localhost:3000) auf unsere API zugreifen
# (CORS = Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Erlaube Anfragen von überall (für Demos OK, nicht für Production!)
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==============================================================================
# SCHRITT 2: MODELL LADEN
# ==============================================================================

# ===== DEVICE AUSWAHL (GPU oder CPU) =====
# Unterstützt NVIDIA CUDA, Apple Silicon MPS, oder CPU

if torch.cuda.is_available():
    DEVICE = "cuda"
    device_name = "NVIDIA GPU (CUDA)"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    device_name = "Apple Silicon GPU (MPS)"
else:
    DEVICE = "cpu"
    device_name = "CPU"

ARTIFACTS = Path("artifacts")

print(f"🚀 Lade Modell auf {device_name} ({DEVICE})...")

# Lade die gespeicherten Klassennamen
classes = json.loads((ARTIFACTS / "classes.json").read_text())
print(f"   Klassen: {classes}")

# Rekonstruiere das Modell (exakt wie in train.py und predict.py)
model = models.resnet18(weights=None)
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(in_features, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, len(classes))
)

# Lade trainierte Gewichte
ckpt = torch.load(ARTIFACTS / "model.pt", map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE).eval()

print("   ✅ Modell geladen!")

# ==============================================================================
# SCHRITT 3: BILDVORBEREITUNG
# ==============================================================================
"""
Bilder müssen genau so vorbereitet werden wie beim Training/Vorhersagen!
Sonst sind die Vorhersagen falsch.
"""

image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ==============================================================================
# SCHRITT 4: API ENDPUNKT FÜR VORHERSAGEN
# ==============================================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    API Endpunkt zum Klassifizieren eines Bildes.

    Parameter:
        file: Ein hochgeladenes Bild (JPG, PNG, etc.)

    Rückgabe:
        JSON mit:
        - label: Die beste Vorhersage (z.B. "katze")
        - confidence: Wie sicher (0.0-1.0, z.B. 0.95 = 95%)
        - probabilities: Wahrscheinlichkeiten für alle Klassen
    """
    try:
        # ===== SCHRITT 1: BILD LESEN =====
        img_bytes = await file.read()
        img = Image.open(BytesIO(img_bytes)).convert("RGB")

        # ===== SCHRITT 2: BILD VORBEREITEN =====
        x = image_transform(img)
        x = x.unsqueeze(0).to(DEVICE)  # Füge Batch-Dimension hinzu

        # ===== SCHRITT 3: VORHERSAGE MACHEN =====
        with torch.no_grad():  # Keine Gradienten nötig (spart Speicher)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy().tolist()

        # ===== SCHRITT 4: BESTE KLASSE FINDEN =====
        idx = int(torch.argmax(torch.tensor(probs)))
        label = classes[idx]
        confidence = float(probs[idx])

        # ===== SCHRITT 5: SCHÖNE AUSGABE =====
        probabilities = {c: round(float(p), 4) for c, p in zip(classes, probs)}

        print(f"✨ Vorhersage: {label} ({confidence:.1%})")

        # Berechne zusätzliche Debug-Informationen
        sorted_probs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        second_best = sorted_probs[1] if len(sorted_probs) > 1 else ("N/A", 0.0)
        confidence_gap = confidence - second_best[1]

        return {
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "debug": {
                "device": DEVICE,
                "device_name": device_name,
                "image_original_size": f"{img.size[0]}x{img.size[1]}",
                "image_processed_size": "224x224",
                "model": "ResNet18",
                "model_path": str(ARTIFACTS / "model.pt"),
                "classes": classes,
                "num_classes": len(classes),
                "predicted_index": idx,
                "second_best_class": second_best[0],
                "second_best_confidence": round(float(second_best[1]), 4),
                "confidence_gap": round(float(confidence_gap), 4),
                "all_predictions_sorted": [
                    {"class": c, "probability": round(float(p), 4)}
                    for c, p in sorted_probs
                ]
            }
        }

    except Exception as e:
        # Falls etwas schief geht, gib Fehlermeldung zurück
        import traceback
        traceback.print_exc()
        return {"error": f"Fehler bei Verarbeitung: {str(e)}"}


# ==============================================================================
# SCHRITT 5: STARTENDPUNKT & DOKUMENTATION
# ==============================================================================

@app.get("/")
def root():
    """
    Startseite mit Dokumentation.
    Wird gezeigt wenn man http://localhost:8000/ öffnet.
    """
    return {
        "message": "🤖 Bildklassifizierungs-API",
        "version": "1.0",
        "endpoints": {
            "GET /": "Diese Nachricht",
            "POST /predict": "Bild hochladen und klassifizieren",
            "GET /docs": "Interaktive API-Dokumentation (Swagger)",
            "GET /redoc": "Alternative Dokumentation"
        },
        "usage": {
            "python": "requests.post('http://localhost:8000/predict', files={'file': open('bild.jpg', 'rb')})",
            "curl": "curl -X POST -F 'file=@bild.jpg' http://localhost:8000/predict",
            "browser": "Gehe zu http://localhost:8000/docs"
        }
    }


# ==============================================================================
# SCHRITT 6: SERVERNAME & START-INFO
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 WEBSERVER STARTET")
    print("="*60)
    print("\nUm den Server zu starten, führe aus:")
    print("  uvicorn serve_model:app --reload --host 0.0.0.0 --port 8000")
    print("\nDann öffne im Browser:")
    print("  http://localhost:8000/docs")
    print("\nOder nutze mit Python:")
    print("  import requests")
    print("  response = requests.post('http://localhost:8000/predict',")
    print("    files={'file': open('bild.jpg', 'rb')})")
    print("  print(response.json())")
    print("\n" + "="*60)