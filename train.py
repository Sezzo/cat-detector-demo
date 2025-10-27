# ==============================================================================
# BILDKLASSIFIZIERUNGS-TRAININGS-SCRIPT (vereinfacht)
# ==============================================================================
# Dieses Script trainiert ein "Künstliches Neuronales Netz" um Bilder in
# Kategorien einzuordnen (z.B. Katze vs. Hund)
# ==============================================================================

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix

# SSL-Fix für macOS (temporär für Download der Gewichte)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# ===== EINSTELLUNGEN (einfache Parameter) =====
DATA_DIR = Path("data")                    # Wo sind die Trainingsdaten?
ARTIFACTS = Path("artifacts")             # Wo speichern wir das trainierte Modell?
ARTIFACTS.mkdir(exist_ok=True)

BATCH_SIZE = 128                            # Wie viele Bilder verarbeiten wir gleichzeitig?
EPOCHS = 15                                # Wie oft zeigen wir dem Modell alle Bilder?
LR = 3e-4                                  # Lerngeschwindigkeit (Learning Rate)
PATIENCE = 3                               # Nach wie vielen Epochen ohne Verbesserung abbrechen?
IMG_SIZE = 224                             # Bildgröße: alle Bilder werden auf 224x224 resized

# ===== DEVICE AUSWAHL (GPU oder CPU) =====
# Unterstützt:
# - NVIDIA GPUs (CUDA) für Windows/Linux
# - Apple Silicon (MPS) für MacBook Pro M1/M2/M3
# - CPU als Fallback

if torch.cuda.is_available():
    DEVICE = "cuda"
    device_name = "NVIDIA GPU (CUDA)"
elif torch.backends.mps.is_available():
    # Apple Silicon (MacBook Pro M1, M2, M3, etc.)
    DEVICE = "mps"
    device_name = "Apple Silicon GPU (MPS)"
else:
    DEVICE = "cpu"
    device_name = "CPU (langsamer)"

print(f"🖥️  Trainiere auf: {device_name}")
print(f"   Device: {DEVICE}")

# ==============================================================================
# SCHRITT 1: DATEN VORBEREITEN
# ==============================================================================
def make_loaders():
    """
    Diese Funktion bereitet die Trainingsdaten vor und lädt sie.

    Was passiert hier?
    - Bilder werden verkleinert (für schnelleres Training)
    - Für Training: Bilder werden leicht verändert (gedreht, gespiegelt) um mehr Varianz zu haben
    - Für Validierung: Bilder werden unverändert geladen (nur resized)
    - Bilder werden in Batches gruppiert (mehrere Bilder gleichzeitig verarbeiten)
    """

    # Vorbereitung TRAININGS-BILDER: Mit Vergrößerung/Variation (damit lernt das Modell besser)
    train_tf = transforms.Compose([
        transforms.Resize(256),                     # Verkleinere auf 256 Pixel
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),  # Zufälliger Schnitt
        transforms.RandomHorizontalFlip(p=0.5),     # 50% Chance: spiegeln
        transforms.ToTensor(),                      # In Zahlen umwandeln (0-1)
        transforms.Normalize(                       # Normalisieren (Standard-Werte)
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]),
    ])

    # Vorbereitung VALIDIERUNGS-BILDER: Ohne Vergrößerung (realistisches Testen)
    val_tf = transforms.Compose([
        transforms.Resize(256),                     # Verkleinere auf 256 Pixel
        transforms.CenterCrop(IMG_SIZE),            # Mittlerer Teil
        transforms.ToTensor(),                      # In Zahlen umwandeln (0-1)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]),
    ])

    # Lade Bilder aus Ordnern
    # Ordnerstruktur: data/train/klasse1/, data/train/klasse2/, etc.
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=val_tf)

    # Gewichte für Klassen (falls eine Klasse viel häufiger ist als andere)
    # z.B. wenn wir 900 Katzen und 100 Hunde haben
    counts = np.bincount(train_ds.targets)
    class_weights = (counts.sum() / (len(counts) * counts)).astype(np.float32)
    class_weights = torch.tensor(class_weights, device=DEVICE)

    # DataLoader: Organisiert Bilder in Gruppen (Batches)
    # shuffle=True bei Training: zufällige Reihenfolge (besseres Lernen)
    # shuffle=False bei Validierung: für reproduzierbare Ergebnisse
    # num_workers: Auf Mac sollte das 0 sein (kann Probleme verursachen)
    num_workers = 0 if DEVICE == "mps" else 4

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=num_workers)

    return train_loader, val_loader, train_ds.classes, class_weights

# ==============================================================================
# SCHRITT 2: MODELL BAUEN
# ==============================================================================
def build_model(num_classes=2):
    """
    Erstellt ein neuronales Netzwerk zur Bildklassifizierung.

    Konzept: Transfer Learning (Wiederverwendung)
    - Wir nutzen ein vortrainiertes Modell (ResNet18)
    - Das Modell hat bereits "gelernt", Bilder zu verstehen (Kanten, Formen, etc.)
    - Wir ersetzen nur den letzten Teil, um unsere spezifische Aufgabe zu lösen
    - Ist viel schneller und besser als von Null an zu trainieren!
    """

    # Lade ein vortrainiertes Modell (trainiert auf Millionen von Bildern)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # "Einfrieren" der ersten Schichten (sie lernen nicht mehr)
    # Diese haben bereits grundlegende Fähigkeiten (Linien, Farben erkennen)
    for p in model.parameters():
        p.requires_grad = False

    # Ersetze den letzten Teil des Modells
    # Der ursprüngliche Teil war für 1000 Klassen ausgelegt
    # Wir brauchen nur 2 Klassen (z.B. Katze/Hund)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 128),        # 512 Eingaben → 128 Ausgaben
        nn.ReLU(),                          # Aktivierungsfunktion (macht Netzwerk nicht-linear)
        nn.Dropout(0.2),                    # Dropout: Zufälliges Deaktivieren (verhindert Überanpassung)
        nn.Linear(128, num_classes)         # 128 Eingaben → 2 Ausgaben (unsere Klassen)
    )
    return model

# ==============================================================================
# HILFS-FUNKTIONEN
# ==============================================================================
def accuracy(logits, y):
    """
    Berechnet die Genauigkeit: Wie viele Vorhersagen waren richtig?
    z.B. 8 von 10 Bilder richtig = 80% Accuracy
    """
    preds = logits.argmax(dim=1)  # Nimm die beste Vorhersage
    return (preds == y).float().mean().item()  # Vergleiche mit echtem Label


@torch.no_grad()  # Kein Speicher für Rückwärts-Berechnungen nötig (schneller!)
def evaluate(model, loader, criterion):
    """
    Testet das Modell auf einem Datensatz (Validierung oder Test).
    Gibt den durchschnittlichen Fehler (Loss) und die Genauigkeit zurück.
    """
    model.eval()  # Schalte in "Test-Modus" um (kein Lernen!)
    total_loss = total_acc = 0.0
    n = 0
    all_preds, all_true = [], []

    # Gehe durch alle Batches
    for x, y in loader:
        # Verschiebe Daten auf GPU/CPU
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        # Vorhersage machen
        logits = model(x)
        loss = criterion(logits, y)  # Berechne Fehler

        bs = y.size(0)  # Batch-Größe
        total_loss += loss.item() * bs
        total_acc  += accuracy(logits, y) * bs
        n += bs

        # Speichere Vorhersagen für späteren Report
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_true.append(y.cpu().numpy())

    # Konvertiere zu NumPy Arrays
    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_true  = np.concatenate(all_true)  if all_true  else np.array([])

    # Gebe Durchschnitte zurück
    return total_loss / max(n, 1), total_acc / max(n, 1), all_preds, all_true

# ==============================================================================
# SCHRITT 3: TRAININGS-LOOP (HAUPTPROGRAMM)
# ==============================================================================
def main():
    """
    Trainiert das Modell!

    Was passiert hier:
    1. Laden von Daten
    2. Modell erstellen
    3. Loop: Für jede Epoche:
       - Modell mit Trainingsdaten trainieren
       - Mit Validierungsdaten testen
       - Bestes Modell speichern
    """

    # ===== 1. DATEN LADEN =====
    print("\n📂 Lade Trainingsdaten...")
    train_loader, val_loader, classes, class_weights = make_loaders()
    print(f"Klassen gefunden: {classes}")

    # ===== 2. MODELL ERSTELLEN =====
    print("\n🧠 Erstelle Modell...")
    model = build_model(num_classes=len(classes)).to(DEVICE)

    # Öffne den letzten Trainingslayer für Fine-Tuning
    # Das verbessert oft die Ergebnisse (aber kostet auch mehr Zeit)
    for p in model.layer4.parameters():
        p.requires_grad = True

    # ===== 3. TRAININGS-SETUP =====
    # Loss-Funktion: Misst wie falsch die Vorhersagen sind
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer: Der "Lernalgorithmus" (Adam ist meistens gut)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    # Speichere die Klassennamen für später (zum Vorhersagen)
    (ARTIFACTS / "classes.json").write_text(json.dumps(classes))

    # ===== 4. HAUPTTRAININGSCHLEIFE =====
    print(f"\n🚀 Starte Training für {EPOCHS} Epochen...\n")

    for epoch in range(1, EPOCHS + 1):
        # --- TRAINING PHASE ---
        model.train()  # Schalte in "Lern-Modus" um
        tr_loss = tr_acc = 0.0
        n = 0

        # Gehe durch alle Trainings-Batches
        for x, y in train_loader:
            # Verschiebe auf GPU/CPU
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            # WICHTIG: Lösche alte Gradienten
            optimizer.zero_grad()

            # Vorhersage machen
            logits = model(x)
            loss = criterion(logits, y)  # Wie falsch sind wir?

            # Rückwärts-Propagation: Berechne wie viel jedes Neuron beigetragen hat
            loss.backward()

            # Gewichte anpassen basierend auf Gradienten
            optimizer.step()

            # Speichere Statistiken
            bs = y.size(0)
            tr_loss += loss.item() * bs
            tr_acc  += accuracy(logits, y) * bs
            n += bs

        # Durchschnitte berechnen
        tr_loss /= max(n, 1)
        tr_acc  /= max(n, 1)

        # --- VALIDIERUNGS PHASE ---
        val_loss, val_acc, val_preds, val_true = evaluate(model, val_loader, criterion)

        # Gebe Fortschritt aus
        print(f"[Epoche {epoch:02d}/{EPOCHS}] "
              f"Training: Loss={tr_loss:.4f}, Accuracy={tr_acc:.3f} | "
              f"Validierung: Loss={val_loss:.4f}, Accuracy={val_acc:.3f}")

        # --- SPEICHERN BEI VERBESSERUNG ---
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0

            # Speichere das beste Modell
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
            }, ARTIFACTS / "model.pt")
            print(f"✅ Neues bestes Modell! (Accuracy: {val_acc:.3f})")
        else:
            epochs_no_improve += 1

        # --- EARLY STOPPING ---
        # Stoppe wenn sich nichts mehr verbessert
        if epochs_no_improve >= PATIENCE:
            print(f"\n⏹️  Training gestoppt! Keine Verbesserung in {PATIENCE} Epochen.")
            break

    # ===== 5. ABSCHLUSS-REPORT =====
    print(f"\n✨ Bestes Modell: Epoche {best_epoch} mit {best_val_acc:.3f} Accuracy")

    # Lade das beste trainierte Modell
    ckpt = torch.load(ARTIFACTS / "model.pt", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Teste es noch mal
    _, _, val_preds, val_true = evaluate(model, val_loader, criterion)

    if val_preds.size and val_true.size:
        print("\n" + "="*60)
        print("📊 DETAILLIERTER VALIDIERUNGSREPORT")
        print("="*60)

        # ===== METRIKEN PRO KLASSE =====
        print("\n📈 Metriken für jede Klasse:")
        print("   (Precision = wie oft ist das Modell richtig wenn es sagt XY?)")
        print("   (Recall = wie viele von XY erkannte das Modell wirklich?)")
        print("   (F1-Score = Durchschnitt von Precision und Recall)\n")
        print(classification_report(val_true, val_preds, target_names=classes, digits=3))

        # ===== CONFUSION MATRIX MIT ERKLÄRUNG =====
        print("\n" + "="*60)
        print("🎯 CONFUSION MATRIX (wo macht das Modell Fehler?)")
        print("="*60)
        print("\nDie Matrix zeigt:")
        print("- ZEILEN = Was war wirklich im Bild?")
        print("- SPALTEN = Was hat das Modell vorhergesagt?")
        print("- DIAGONALE = Richtige Vorhersagen ✅")
        print("- NEBENDIAGONALE = Falsche Vorhersagen ❌\n")

        # Confusion Matrix berechnen
        cm = confusion_matrix(val_true, val_preds)

        # Schöne Ausgabe der Confusion Matrix
        print(f"{'':20} {'Vorhersage: ' + classes[0]:20} {'Vorhersage: ' + classes[1]}")
        print(f"{'Echte: ' + classes[0]:20} {cm[0, 0]:20} {cm[0, 1]}")
        print(f"{'Echte: ' + classes[1]:20} {cm[1, 0]:20} {cm[1, 1]}")

        # Berechne nützliche Metriken aus der Confusion Matrix
        total_correct = cm[0, 0] + cm[1, 1]
        total_samples = cm.sum()
        overall_accuracy = (total_correct / total_samples) * 100

        # Fehleranalyse
        false_positives = cm[0, 1]  # Falsch als Klasse 1 klassifiziert
        false_negatives = cm[1, 0]  # Falsch als Klasse 0 klassifiziert

        print(f"\n📊 Zusammenfassung:")
        print(f"   Insgesamt richtig: {total_correct}/{total_samples} ({overall_accuracy:.1f}%)")
        if false_positives > 0:
            print(f"   ⚠️  {false_positives} mal: {classes[0]} → fälschlicherweise als {classes[1]} erkannt")
        if false_negatives > 0:
            print(f"   ⚠️  {false_negatives} mal: {classes[1]} → fälschlicherweise als {classes[0]} erkannt")
        if false_positives == 0 and false_negatives == 0:
            print(f"   ✨ Perfekt! Keine Fehler gemacht!")
    else:
        print("⚠️  Keine Validierungsbeispiele gefunden.")

if __name__ == "__main__":
    main()
