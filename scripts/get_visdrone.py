"""VisDrone-DET загрузка через ultralytics-CDN + конвертация в YOLO-формат.

Использует тот же скрипт, что и VisDrone.yaml, но явным вызовом, чтобы
скачать один раз в ./data. Тяжёлое – вне git (.gitignore: data/).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultralytics.utils import ASSETS_URL, TQDM
from ultralytics.utils.downloads import download

DIR = Path(__file__).resolve().parent.parent / "data" / "VisDrone"

def visdrone2yolo(dir, split, source_name=None):
    import shutil
    from PIL import Image

    source_dir = dir / (source_name or f"VisDrone2019-DET-{split}")
    images_dir = dir / "images" / split
    labels_dir = dir / "labels" / split
    labels_dir.mkdir(parents=True, exist_ok=True)
    if (source_images_dir := source_dir / "images").exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        for img in source_images_dir.glob("*.jpg"):
            img.rename(images_dir / img.name)
    for f in TQDM((source_dir / "annotations").glob("*.txt"), desc=f"Converting {split}"):
        img_size = Image.open(images_dir / f.with_suffix(".jpg").name).size
        dw, dh = 1.0 / img_size[0], 1.0 / img_size[1]
        lines = []
        for row in [x.split(",") for x in f.read_text(encoding="utf-8").strip().splitlines()]:
            if row[4] != "0":
                x, y, w, h = map(int, row[:4])
                cls = int(row[5]) - 1
                lines.append(f"{cls} {(x + w / 2) * dw:.6f} {(y + h / 2) * dh:.6f} {w * dw:.6f} {h * dh:.6f}\n")
        (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")
    shutil.rmtree(source_dir, ignore_errors=True)

def main():
    urls = [f"{ASSETS_URL}/VisDrone2019-DET-{s}.zip" for s in ("train", "val", "test-dev")]
    print(f"-> {DIR}", flush=True)
    download(urls, dir=DIR, threads=4)
    for folder, split in {"VisDrone2019-DET-train": "train", "VisDrone2019-DET-val": "val",
                          "VisDrone2019-DET-test-dev": "test"}.items():
        visdrone2yolo(DIR, split, folder)
    n_train = len(list((DIR / "images/train").glob("*.jpg")))
    n_val = len(list((DIR / "images/val").glob("*.jpg")))
    print(f"OK: train={n_train}, val={n_val}", flush=True)

if __name__ == "__main__":
    main()
