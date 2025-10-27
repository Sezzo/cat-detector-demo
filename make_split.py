# make_split.py
import random
import shutil
from pathlib import Path

RAW = Path("data/raw")
OUT_TRAIN = Path("data/train")
OUT_VAL = Path("data/val")
CLASSES = ["cat", "not_cat"]
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

SPLIT = 0.2   # 20% Validation
SEED = 42

def gather_images(folder: Path):
    files = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in VALID_EXT:
            files.append(p)
    return files

def copy_to_structure(files, label: str):
    # Split
    n = len(files)
    k = int(round(n * SPLIT))
    val_files = files[:k]
    train_files = files[k:]
    # Copy
    (OUT_TRAIN / label).mkdir(parents=True, exist_ok=True)
    (OUT_VAL / label).mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(train_files):
        dst = OUT_TRAIN / label / f"{label}_{i:06d}{src.suffix.lower()}"
        shutil.copy2(src, dst)
    for i, src in enumerate(val_files):
        dst = OUT_VAL / label / f"{label}_{i:06d}{src.suffix.lower()}"
        shutil.copy2(src, dst)
    return len(train_files), len(val_files)

if __name__ == "__main__":
    random.seed(SEED)

    # Zielordner neu anlegen (vorher leeren)
    if OUT_TRAIN.exists(): shutil.rmtree(OUT_TRAIN)
    if OUT_VAL.exists(): shutil.rmtree(OUT_VAL)

    OUT_TRAIN.mkdir(parents=True, exist_ok=True)
    OUT_VAL.mkdir(parents=True, exist_ok=True)

    for label in CLASSES:
        src = RAW / label
        assert src.exists(), f"Fehlt: {src}"
        files = gather_images(src)
        random.shuffle(files)
        ntr, nva = copy_to_structure(files, label)
        print(f"{label}: train={ntr}  val={nva}")

    print("Split fertig → data/train & data/val")
