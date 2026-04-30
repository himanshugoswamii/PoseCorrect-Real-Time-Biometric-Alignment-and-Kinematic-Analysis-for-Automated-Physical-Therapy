"""
Offline script: download Yoga-82 subset images, extract MediaPipe landmarks,
train a k-NN pose classifier, and save it as pose_classifier.pkl.

Reads image URLs directly from the Yoga-82 dataset link files.

Usage:
    python build_classifier.py [--yoga82 Yoga-82/Yoga-82] [--max-per-class 150]
"""

import os
import sys
import argparse
import concurrent.futures
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import joblib

from pose_utils import normalize_landmarks, NUM_LANDMARKS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker.task")
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")

YOGA82_CLASS_MAP = {
    "Warrior_II_Pose_or_Virabhadrasana_II_": "Warrior II",
    "Plank_Pose_or_Kumbhakasana_":           "Plank",
    "Cobra_Pose_or_Bhujangasana_":           "Cobra Pose",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ===================================================================
#  Step 1: Download images from Yoga-82 link files
# ===================================================================

def parse_link_file(link_path: str) -> list[tuple[str, str]]:
    """Parse a Yoga-82 link file. Returns [(filename, url), ...]."""
    entries = []
    with open(link_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                fname = os.path.basename(parts[0])
                url = parts[1]
                entries.append((fname, url))
    return entries


def download_image(url: str, dest: str, timeout: int = 10) -> bool:
    if os.path.isfile(dest):
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if len(data) < 500:
                return False
            with open(dest, "wb") as f:
                f.write(data)
        return True
    except Exception:
        return False


def download_class_images(
    link_file: str, class_dir: str, max_images: int
) -> int:
    """Download images for one class. Returns count of images available."""
    os.makedirs(class_dir, exist_ok=True)

    existing = [f for f in os.listdir(class_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    if len(existing) >= max_images:
        print(f"    Already have {len(existing)} images, skipping download")
        return len(existing)

    entries = parse_link_file(link_file)
    needed = max_images - len(existing)
    to_download = []
    for fname, url in entries:
        dest = os.path.join(class_dir, fname)
        if not os.path.isfile(dest):
            to_download.append((url, dest))
        if len(to_download) >= needed:
            break

    if not to_download:
        return len(existing)

    print(f"    Downloading {len(to_download)} images (have {len(existing)}, want {max_images})...")

    success = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(download_image, url, dest): (url, dest)
            for url, dest in to_download
        }
        for future in concurrent.futures.as_completed(futures):
            if future.result():
                success += 1

    total = len([f for f in os.listdir(class_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTS])
    print(f"    Downloaded {success}/{len(to_download)} new images ({total} total)")
    return total


# ===================================================================
#  Step 2: Extract landmarks
# ===================================================================

def extract_landmarks_from_image(landmarker, image_path: str):
    try:
        mp_image = mp.Image.create_from_file(image_path)
    except Exception:
        return None
    result = landmarker.detect(mp_image)
    if not result.pose_world_landmarks:
        return None
    world_lms = result.pose_world_landmarks[0]
    if len(world_lms) < NUM_LANDMARKS:
        return None
    return world_lms


def collect_dataset(landmarker):
    """Walk dataset folders, extract and normalize landmarks."""
    X_list, y_list = [], []

    for folder_name, pose_label in [
        ("Warrior_II", "Warrior II"),
        ("Plank", "Plank"),
        ("Cobra", "Cobra Pose"),
    ]:
        folder = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(folder):
            print(f"  [SKIP] {folder} not found")
            continue

        files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        print(f"  {pose_label}: processing {len(files)} images...")

        success = 0
        for fname in files:
            fpath = os.path.join(folder, fname)
            lms = extract_landmarks_from_image(landmarker, fpath)
            if lms is None:
                continue
            vec = normalize_landmarks(lms)
            X_list.append(vec)
            y_list.append(pose_label)
            success += 1

        print(f"    -> {success} poses extracted")

    return np.array(X_list), np.array(y_list)


# ===================================================================
#  Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="Build k-NN pose classifier from Yoga-82")
    parser.add_argument("--yoga82", default=os.path.join(SCRIPT_DIR, "Yoga-82", "Yoga-82"),
                        help="Path to Yoga-82 root (containing yoga_dataset_links/)")
    parser.add_argument("--max-per-class", type=int, default=150,
                        help="Max images to download per class")
    parser.add_argument("--model", default=os.path.join(SCRIPT_DIR, "pose_classifier.pkl"),
                        help="Output path for trained model")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors")
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        print(f"[ERROR] MediaPipe model not found: {MODEL_PATH}")
        sys.exit(1)

    links_dir = os.path.join(args.yoga82, "yoga_dataset_links")
    if not os.path.isdir(links_dir):
        print(f"[ERROR] Yoga-82 links folder not found: {links_dir}")
        sys.exit(1)

    # --- Step 1: Download ---
    print("[1/3] Downloading Yoga-82 subset images...")
    folder_map = {
        "Warrior_II_Pose_or_Virabhadrasana_II_": "Warrior_II",
        "Plank_Pose_or_Kumbhakasana_":           "Plank",
        "Cobra_Pose_or_Bhujangasana_":           "Cobra",
    }
    for yoga82_name, local_folder in folder_map.items():
        link_file = os.path.join(links_dir, yoga82_name + ".txt")
        if not os.path.isfile(link_file):
            print(f"  [WARN] Link file not found: {link_file}")
            continue
        class_dir = os.path.join(DATASET_DIR, local_folder)
        print(f"  {local_folder}:")
        download_class_images(link_file, class_dir, args.max_per_class)

    # --- Step 2: Extract landmarks ---
    print("\n[2/3] Extracting landmarks with MediaPipe...")
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        X, y = collect_dataset(landmarker)

    if len(X) == 0:
        print("[ERROR] No landmarks extracted. Check downloaded images.")
        sys.exit(1)

    unique, counts = np.unique(y, return_counts=True)
    print(f"\n[3/3] Training k-NN (k={args.k}) on {len(X)} samples, {len(unique)} classes")
    for cls, cnt in zip(unique, counts):
        print(f"  {cls}: {cnt} samples")

    knn = KNeighborsClassifier(n_neighbors=min(args.k, len(X)), metric="cosine")

    if len(X) >= 5 and all(c >= 2 for c in counts):
        cv_folds = min(5, min(counts))
        scores = cross_val_score(knn, X, y, cv=cv_folds, scoring="accuracy")
        print(f"  Cross-val accuracy: {scores.mean():.1%} (+/- {scores.std():.1%})")

    knn.fit(X, y)

    print(f"\nSaving model to {args.model}")
    joblib.dump(knn, args.model)
    print("[DONE] Classifier ready. Run pose_estimation.py to use it.")


if __name__ == "__main__":
    main()
