# ==============================================================================
# BILDKLASSIFIZIERUNGS-VORHERSAGE-SCRIPT (vereinfacht)
# ==============================================================================
# Dieses Script nutzt das trainierte Modell um neue Bilder einzuordnen.
# Einfach aufrufen mit: python predict.py <bildpfad>
# ==============================================================================

import json
from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

# ==============================================================================
# SCHRITT 1: EINRICHTUNG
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

ARTIFACTS = Path("artifacts")  # Wo ist das trainierte Modell?

print(f"Nutze für Vorhersagen: {device_name} ({DEVICE})")

# ===== KLASSENNAMEN LADEN =====
# Die Klassennamen wurden während des Trainings gespeichert
# z.B. ["Katze", "Hund"] oder ["Katze", "Nicht-Katze"]
classes = json.loads((ARTIFACTS / "classes.json").read_text())
print(f"Klassen: {classes}")

# ==============================================================================
# SCHRITT 2: MODELL LADEN (das trainierte Gehirn)
# ==============================================================================
"""
Wir müssen hier das GLEICHE Modell aufbauen wie beim Training
und dann die gespeicherten Gewichte laden.
"""

# Stelle das Modell zusammen (exakt wie in train.py)
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Friere die ersten Schichten ein (sie brauchen nicht zu lernen)
for p in model.parameters():
    p.requires_grad = False

# Ersetze den Kopf (für unsere 2 Klassen)
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(in_features, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, len(classes))
)

# Lade die gespeicherten Gewichte vom Training
ckpt = torch.load(ARTIFACTS / "model.pt", map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE)
model.eval()  # Schalte in "Vorhersage-Modus" um (kein Lernen!)

# ==============================================================================
# SCHRITT 3: BILDVORBEREITUNG
# ==============================================================================
"""
Bilder müssen vor der Vorhersage genau so vorbereitet werden
wie beim Training - nur dann funktionieren die Vorhersagen!
"""

image_transform = transforms.Compose([
    transforms.Resize(256),                     # Verkleinere auf 256 Pixel
    transforms.CenterCrop(224),                 # Schneide Mitte auf 224x224
    transforms.ToTensor(),                      # Konvertiere zu Zahlen (0-1)
    transforms.Normalize(                       # Normalisiere mit Standard-Werten
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
])

# ==============================================================================
# SCHRITT 4: VORHERSAGE-FUNKTION
# ==============================================================================

@torch.no_grad()  # Speichern sparen: Wir brauchen keine Gradienten zum Vorhersagen!
def predict(image_path: str):
    """
    Macht eine Vorhersage für ein Bild.

    Was passiert:
    1. Öffne das Bild
    2. Vorbereite es (resize, normalize)
    3. Schicke es durch das Modell
    4. Konvertiere Ausgabe zu Wahrscheinlichkeiten
    5. Gebe beste Klasse + Konfidenz zurück

    Parameter:
        image_path: Pfad zum Bild (z.B. "foto.jpg")

    Rückgabe:
        Tuple mit:
        - Beste Klasse (z.B. "Katze")
        - Konfidenz der besten Klasse (0.0 - 1.0, z.B. 0.95 = 95%)
        - Dict mit Wahrscheinlichkeiten für alle Klassen
    """

    # ===== SCHRITT 1: BILD ÖFFNEN =====
    img = Image.open(image_path).convert("RGB")
    print(f"📷 Bild geladen: {image_path}")

    # ===== SCHRITT 2: BILD VORBEREITEN =====
    # Wende die gleiche Transformation an wie beim Training
    x = image_transform(img)

    # Füge "Batch-Dimension" hinzu (Modell erwartet Gruppe von Bildern, nicht eins)
    # z.B. aus (3, 224, 224) wird (1, 3, 224, 224)
    x = x.unsqueeze(0).to(DEVICE)

    # ===== SCHRITT 3: VORHERSAGE =====
    logits = model(x)  # Roh-Ausgabe des Modells

    # Konvertiere Roh-Ausgabe zu Wahrscheinlichkeiten
    # "Softmax" bedeutet: "Alle Wahrscheinlichkeiten zusammen ergeben 100%"
    # z.B. 95% Katze, 5% Hund
    probs = torch.softmax(logits, dim=1).cpu().numpy().ravel()

    # ===== SCHRITT 4: BESTE KLASSE FINDEN =====
    best_idx = int(probs.argmax())  # Index der höchsten Wahrscheinlichkeit
    best_class = classes[best_idx]  # Name der Klasse
    best_confidence = float(probs[best_idx])  # Wie sicher sind wir? (0-1)

    # ===== SCHRITT 5: ALLE WAHRSCHEINLICHKEITEN ALS DICT =====
    # Erstelle ein schönes Dictionary: {"Katze": 0.95, "Hund": 0.05}
    all_probabilities = {c: float(p) for c, p in zip(classes, probs)}

    return best_class, best_confidence, all_probabilities


# ==============================================================================
# SCHRITT 5: HAUPTPROGRAMM
# ==============================================================================

if __name__ == "__main__":
    import sys

    # ===== EINGABE LESEN =====
    if len(sys.argv) < 2:
        print("❌ Fehler: Bild-Pfad erforderlich!")
        print(f"   Beispiel: python predict.py foto.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    # ===== VORHERSAGE MACHEN =====
    print("\n🤔 Analysiere Bild...\n")
    predicted_class, confidence, probabilities = predict(image_path)

    # ===== ERGEBNISSE AUSGEBEN =====
    print("\n" + "="*60)
    print("🎯 VORHERSAGE-ERGEBNIS")
    print("="*60)
    print(f"\n✨ Das Bild zeigt wahrscheinlich: {predicted_class}")
    print(f"   Sicherheit: {confidence:.1%}")

    print("\n📊 Wahrscheinlichkeiten für alle Klassen:")
    for class_name, prob in probabilities.items():
        bar_length = int(prob * 30)  # Visualisierungsbalken
        bar = "█" * bar_length + "░" * (30 - bar_length)
        print(f"   {class_name:15} | {bar} | {prob:.1%}")

    print("\n" + "="*60)
