"""подготовка UA-DETRAC к нашим макетам.

Источник: HF abhineet123/ua_detrac (официальные зипы train/test, перепакованы
в папки detrac_<i>_MVI_*; аннотации – официальные XML из kalyan1729/trafficmanagementdataset,
CC-BY-4.0). Все объекты – один класс "vehicle" (метки car/bus/van в XML нет).

Делает:
  1) data/UA-DETRAC/<MVI>/frameNNNNN.jpg (симлинки) + gt.json {номер_кадра:
     {wh, boxes[[0,x1,y1,x2,y2]]}} – макет video_pilot.load_scenes – только
     тестовые последовательности с XML (34 сцены);
  2) data/UA-DETRAC/detrac_det/ – YOLO-датасет для фетюна учителя: train –
     каждый STRIDE_TRAIN-й кадр 60 обучающих сцен, val – каждый STRIDE_VAL-й
     кадр первых 4 размеченных тестовых сцен; images – симлинки;
  3) сверку: число кадров XML == число картинок в каждой сцене.

Запуск: python scripts/prep_detrac.py  (после распаковки зипов)
"""
from __future__ import annotations
import json, re, xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "UA-DETRAC" / "raw" / "unpacked"
XML = HERE / "data" / "UA-DETRAC" / "xml" / "DETRAC"
OUT = HERE / "data" / "UA-DETRAC"
STRIDE_TRAIN, STRIDE_VAL = 5, 10
WH = (960, 540)

def xml_frames(path):
    """{num: [(x1,y1,x2,y2), ...]} из официального XML."""
    root = ET.parse(path).getroot()
    out = {}
    for fr in root.findall("frame"):
        num = int(fr.get("num"))
        boxes = []
        for t in fr.iter("target"):
            b = t.find("box")
            l, tp = float(b.get("left")), float(b.get("top"))
            boxes.append((l, tp, l + float(b.get("width")), tp + float(b.get("height"))))
        out[num] = boxes
    return out

def img_name(d, num):
    """В test-зипе кадры imgNNNNN.jpg, в train-зипе – imageNNNNNN.jpg."""
    if (d / "img00001.jpg").exists():
        return d / f"img{num:05d}.jpg"
    return d / f"image{num:06d}.jpg"

def link_to(link, target):
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)

def main():
    seqs = {}
    for d in sorted(RAW.iterdir()):
        m = re.match(r"detrac_(\d+)_(MVI_\d+)$", d.name)
        if m and d.is_dir():
            seqs[m.group(2)] = (d, "train" if int(m.group(1)) <= 60 else "test")
    xmls = {p.stem: p for p in XML.glob("*/*/*.xml")}
    print(f"сцен с картинками: {len(seqs)}, с XML: {len(xmls)}")

    n_scenes = n_frames = 0
    for mvi, (d, split) in sorted(seqs.items()):
        if split != "test" or mvi not in xmls:
            continue
        fr = xml_frames(xmls[mvi])
        imgs = sorted(d.glob("img*.jpg"))
        if len(fr) != len(imgs):
            print(f"  ВНИМАНИЕ {mvi}: XML {len(fr)} != картинок {len(imgs)}")
        sd = OUT / mvi
        sd.mkdir(exist_ok=True)
        gt = {}
        for f in imgs:
            num = int(f.stem[3:])
            if num not in fr:
                continue
            link_to(sd / f"frame{num:05d}.jpg",
                    Path("../raw/unpacked") / d.name / f.name)
            gt[str(num)] = {"wh": list(WH), "boxes": [[0, *b] for b in fr[num]]}
        (sd / "gt.json").write_text(json.dumps(gt))
        n_scenes += 1
        n_frames += len(gt)
    print(f"видео-сцен: {n_scenes}, кадров: {n_frames}")

    det = OUT / "detrac_det"
    for sub in ("images/train", "labels/train", "images/val", "labels/val"):
        (det / sub).mkdir(parents=True, exist_ok=True)

    def emit(mvi, d, split, stride, counter):
        fr = xml_frames(xmls[mvi])
        for num, boxes in sorted(fr.items()):
            if num % stride:
                continue
            img = img_name(d, num)
            if not img.exists():
                continue
            link_to(det / f"images/{split}" / f"{mvi}_img{num:05d}.jpg",
                    Path("../../../raw/unpacked") / d.name / img.name)
            w, h = WH
            lines = [f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}"
                     for x1, y1, x2, y2 in boxes]
            (det / f"labels/{split}" / f"{mvi}_img{num:05d}.txt").write_text("\n".join(lines))
            counter[0] += 1

    cnt = [0]
    for mvi, (d, split) in sorted(seqs.items()):
        if split == "train" and mvi in xmls:
            emit(mvi, d, "train", STRIDE_TRAIN, cnt)
    print("train-кадров:", cnt[0])
    val_pool = sorted(mvi for mvi, (d, s) in seqs.items() if s == "test" and mvi in xmls)[:4]
    cnt = [0]
    for mvi in val_pool:
        emit(mvi, seqs[mvi][0], "val", STRIDE_VAL, cnt)
    print("val-кадров:", cnt[0], "| val-сцены:", val_pool)
    (det / "data.yaml").write_text(
        f"path: {det}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [vehicle]\n")

    from PIL import Image
    any_img = next((OUT / "MVI_40905").glob("frame*.jpg"), None)
    if any_img:
        print("разрешение картинки:", Image.open(any_img).size)


if __name__ == "__main__":
    main()
