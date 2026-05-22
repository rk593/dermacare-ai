import os
import random
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image


DATASET_ROOT = Path("dataset") / "IMG_CLASSES"
EDA_DIR = Path("eda")


def ensure_eda_dir() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)


def get_class_folders(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root.resolve()}")
    return sorted([p for p in root.iterdir() if p.is_dir()])


def collect_image_paths_by_class(class_folders: List[Path]) -> Dict[str, List[Path]]:
    by_class: Dict[str, List[Path]] = {}
    for class_dir in class_folders:
        class_name = class_dir.name
        image_files = [
            p
            for p in class_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
        ]
        if image_files:
            by_class[class_name] = image_files
    return by_class


def plot_class_distribution(counts: Dict[str, int]) -> None:
    labels = list(counts.keys())
    values = [counts[c] for c in labels]

    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(range(len(labels))), y=values, palette="viridis")
    plt.xticks(
        ticks=list(range(len(labels))),
        labels=labels,
        rotation=45,
        ha="right",
    )
    plt.xlabel("Class")
    plt.ylabel("Number of images")
    plt.title("Class distribution (all images)")
    plt.tight_layout()

    out_path = EDA_DIR / "class_distribution_all.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_sample_images(by_class: Dict[str, List[Path]], samples_per_class: int = 4) -> None:
    classes = list(by_class.keys())
    n_classes = len(classes)
    if n_classes == 0:
        return

    cols = samples_per_class
    rows = n_classes
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))

    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, class_name in enumerate(classes):
        paths = by_class[class_name]
        chosen = random.sample(paths, min(samples_per_class, len(paths)))
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(chosen):
                img_path = chosen[col_idx]
                try:
                    img = Image.open(img_path).convert("RGB")
                    ax.imshow(img)
                    if col_idx == 0:
                        ax.set_title(class_name, fontsize=10)
                except Exception:
                    continue

    plt.suptitle("Sample images per class", y=0.92)
    plt.tight_layout()
    out_path = EDA_DIR / "sample_images_per_class.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_image_size_distribution(all_image_paths: List[Path]) -> None:
    widths: List[int] = []
    heights: List[int] = []

    for img_path in all_image_paths:
        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception:
            continue
        widths.append(w)
        heights.append(h)

    if not widths:
        return

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.histplot(widths, bins=30, kde=False)
    plt.xlabel("Width (pixels)")
    plt.ylabel("Count")
    plt.title("Image width distribution")

    plt.subplot(1, 2, 2)
    sns.histplot(heights, bins=30, kde=False)
    plt.xlabel("Height (pixels)")
    plt.ylabel("Count")
    plt.title("Image height distribution")

    plt.tight_layout()
    out_path = EDA_DIR / "image_size_distribution.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_class_counts_csv(counts: Dict[str, int]) -> None:
    header = "class_name,num_images\n"
    lines = [header]
    for cls, n in counts.items():
        safe_cls = cls.replace(",", ";")
        lines.append(f"{safe_cls},{n}\n")
    out_path = EDA_DIR / "class_counts.csv"
    with out_path.open("w", encoding="utf-8") as f:
        f.writelines(lines)


def run_eda() -> None:
    ensure_eda_dir()
    class_folders = get_class_folders(DATASET_ROOT)
    by_class = collect_image_paths_by_class(class_folders)

    class_counts = {cls: len(paths) for cls, paths in by_class.items()}
    save_class_counts_csv(class_counts)
    plot_class_distribution(class_counts)

    all_image_paths: List[Path] = []
    for paths in by_class.values():
        all_image_paths.extend(paths)
    plot_image_size_distribution(all_image_paths)
    plot_sample_images(by_class)


if __name__ == "__main__":
    run_eda()

