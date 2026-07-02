#!/usr/bin/env python3
"""
test_two_faces.py – Compare two face images and report cosine similarity.

Uses the project's FaceDetector + FaceRecognizer pipeline to extract
embeddings and compute similarity, helping determine an ideal threshold
for attendance matching.

Usage:
    # Different people
    python test_two_faces.py person_a.jpg person_b.jpg

    # Same person, different photos
    python test_two_faces.py alice_1.jpg alice_2.jpg

    # Pre-cropped face images (skip detection)
    python test_two_faces.py --crop crop_a.jpg crop_b.jpg

The script prints:
  - Embedding dimension
  - Cosine similarity score
  - A verdict based on a configurable threshold (default 0.45).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from typing import Optional, Tuple

import cv2
import numpy as np

# Project imports (assumes running from repo root or PYTHONPATH set)
from core.face_detector import FaceDetector
from core.face_recognizer import FaceRecognizer, cosine_similarity


# ---------------------------------------------------------------------------
# Default threshold (tunable – run this script on known pairs to calibrate)
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLD: float = 0.45


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_image(path: str) -> np.ndarray:
    """Load an image from disk; raise if not found."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def _extract_largest_face(
    detector: FaceDetector, frame: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Detect faces in *frame* and return the crop of the largest one.

    Returns
    -------
    (crop_bgr, confidence) – the cropped face region (BGR) and its
    detection confidence.  Raises RuntimeError if no face is found.
    """
    faces = detector.detect(frame)
    if not faces:
        raise RuntimeError("No face detected in the image.")

    # Pick the face with the largest area (most likely the subject).
    best = max(faces, key=lambda f: f[2] * f[3])  # w * h
    x, y, w, h, conf = best

    # Clamp to image bounds (paranoid safety).
    x = max(0, x)
    y = max(0, y)
    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)

    crop = frame[y : y + h, x : x + w]
    return crop, conf


# ---------------------------------------------------------------------------
# Core comparison
# ---------------------------------------------------------------------------
def compare_images(
    path_a: str,
    path_b: str,
    *,
    use_crop: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
) -> float:
    """Load two images, extract embeddings, and return cosine similarity.

    Parameters
    ----------
    path_a, path_b : str
        Paths to the two face images.
    use_crop : bool
        If True, images are treated as pre-cropped faces and detection
        is skipped.
    threshold : float
        Similarity threshold for the "match / no-match" verdict.
    """
    recognizer = FaceRecognizer()
    detector: Optional[FaceDetector] = None if use_crop else FaceDetector()

    # --- Image A ---
    img_a = _load_image(path_a)
    if use_crop:
        crop_a = img_a
        conf_a = 1.0
    else:
        assert detector is not None
        crop_a, conf_a = _extract_largest_face(detector, img_a)

    # --- Image B ---
    img_b = _load_image(path_b)
    if use_crop:
        crop_b = img_b
        conf_b = 1.0
    else:
        assert detector is not None
        crop_b, conf_b = _extract_largest_face(detector, img_b)

    # --- Embeddings ---
    emb_a = recognizer.extract_embedding(crop_a)
    emb_b = recognizer.extract_embedding(crop_b)
    sim = cosine_similarity(emb_a, emb_b)

    # --- Report ---
    print("=" * 56)
    print("  Face Similarity Report")
    print("=" * 56)
    print(f"  Image A        : {path_a}")
    print(f"  Image B        : {path_b}")
    if not use_crop:
        print(f"  Detection conf : A={conf_a:.3f}  B={conf_b:.3f}")
    print(f"  Embedding dim  : {emb_a.shape[0]}-D")
    print(f"  Cosine sim     : {sim:.6f}")
    print(f"  Threshold      : {threshold}")
    print("-" * 56)

    if sim >= threshold:
        print("  VERDICT        : ✅  MATCH  (same person)")
    else:
        print("  VERDICT        : ❌  NO MATCH  (different people)")
    print("=" * 56)

    return sim


# ---------------------------------------------------------------------------
# Batch mode – compare all pairs in a directory
# ---------------------------------------------------------------------------
def batch_compare(
    dir_path: str,
    *,
    use_crop: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
) -> None:
    """Compare every pair of images in *dir_path* and print a matrix.

    Useful for calibrating the threshold: put all known photos in one
    folder and run this to see pairwise similarities.
    """
    root = Path(dir_path)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(
        [p for p in root.iterdir() if p.suffix.lower() in exts and p.is_file()]
    )
    if len(files) < 2:
        print(f"[batch] Need at least 2 images in {dir_path}, found {len(files)}")
        return

    recognizer = FaceRecognizer()
    detector: Optional[FaceDetector] = None if use_crop else FaceDetector()

    # Extract embeddings for all images
    embeddings: list[tuple[str, np.ndarray]] = []
    for f in files:
        img = _load_image(str(f))
        try:
            if use_crop:
                crop = img
            else:
                assert detector is not None
                crop, _ = _extract_largest_face(detector, img)
            emb = recognizer.extract_embedding(crop)
            embeddings.append((f.name, emb))
            print(f"  [batch] OK  {f.name}")
        except RuntimeError as exc:
            print(f"  [batch] SKIP {f.name}  ({exc})")

    if len(embeddings) < 2:
        print("[batch] Not enough faces found for comparison.")
        return

    # Print pairwise matrix
    n = len(embeddings)
    print("\n" + "=" * 60)
    print("  Pairwise Cosine Similarity Matrix")
    print("=" * 60)
    # Header
    print(f"{'':>20}", end="")
    for name, _ in embeddings:
        print(f"{name[:10]:>12}", end="")
    print()
    # Rows
    for i, (name_i, emb_i) in enumerate(embeddings):
        print(f"{name_i[:20]:>20}", end="")
        for j, (_, emb_j) in enumerate(embeddings):
            sim = cosine_similarity(emb_i, emb_j)
            marker = " ✓" if (i != j and sim >= threshold) else ""
            print(f"{sim:>10.4f}{marker}", end="")
        print()

    print("-" * 60)
    print(f"  Threshold: {threshold}  (✓ = matched pair)")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    # ------------------------------------------------------------------
    # Legacy positional mode: test_two_faces.py a.jpg b.jpg [--crop]
    # Detect this before argparse so subparsers don't reject file paths.
    # ------------------------------------------------------------------
    pos_args = [a for a in sys.argv[1:] if not a.startswith("-")]
    has_crop = "--crop" in sys.argv

    if len(pos_args) == 2 and pos_args[0] not in ("pair", "batch"):
        compare_images(pos_args[0], pos_args[1], use_crop=has_crop)
        return

    # ------------------------------------------------------------------
    # Normal argparse modes
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Compare face similarity between two images or a folder.",
    )
    sub = parser.add_subparsers(dest="mode", help="Comparison mode")

    # --- pairwise ---
    pairwise = sub.add_parser("pair", help="Compare two images")
    pairwise.add_argument("image_a", help="Path to first face image")
    pairwise.add_argument("image_b", help="Path to second face image")
    pairwise.add_argument(
        "--crop",
        action="store_true",
        help="Images are pre-cropped faces (skip detection)",
    )
    pairwise.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Match threshold (default: {DEFAULT_THRESHOLD})",
    )

    # --- batch ---
    batch = sub.add_parser("batch", help="Compare all images in a folder")
    batch.add_argument("dir", help="Directory containing face images")
    batch.add_argument(
        "--crop",
        action="store_true",
        help="Images are pre-cropped faces (skip detection)",
    )
    batch.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Match threshold (default: {DEFAULT_THRESHOLD})",
    )

    args = parser.parse_args()

    if args.mode == "pair":
        compare_images(
            args.image_a, args.image_b,
            use_crop=args.crop,
            threshold=args.threshold,
        )
    elif args.mode == "batch":
        batch_compare(
            args.dir,
            use_crop=args.crop,
            threshold=args.threshold,
        )
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
