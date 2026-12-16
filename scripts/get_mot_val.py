"""распаковка VisDrone-MOT val (HF-зеркало Voxel51, parquet+fiftyone) в
кадры и GT: data/VisDrone-MOT/<scene>/frame<NNNNNN>.jpg + gt.json per scene.

Соответствие строк parquet и документов samples.json проверяется по size_bytes
(точный отпечаток каждого jpeg). GT: bounding_box=[cx,cy,w,h] нормализ. ->
пиксельные xyxy в оригинальном разрешении; ignored_region пропускается.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
DIR = HERE / "data" / "VisDrone-MOT"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]

def main():
    docs = json.load(open(DIR / "samples.json"))["samples"]
    rows = []
    for f in sorted((DIR / "parquet" / "default" / "train").glob("*.parquet")):
        t = pq.read_table(str(f))
        rows.extend(t.column("image").to_pylist())
    import re, collections, io
    from PIL import Image
    def stem(p): return re.sub(r"-\d+$", "", Path(p).stem)
    rg = collections.defaultdict(list)
    for i, r in enumerate(rows): rg[stem(r["path"])].append(i)
    pair = {}
    for di, d in enumerate(docs):
        cand = rg[stem(d["filepath"])]
        key = (d["metadata"]["size_bytes"], d["metadata"]["width"], d["metadata"]["height"])
        pick = None
        for ri in cand:
            if ri in pair.values():
                continue
            b = rows[ri]["bytes"]
            if len(b) != key[0]:
                continue
            w, h = Image.open(io.BytesIO(b)).size
            if (w, h) == key[1:]:
                pick = ri
                break
        assert pick is not None, f"doc {di} ({d['filepath']}) без пары"
        pair[di] = pick
    assert len(pair) == len(docs) == len(set(pair.values()))

    scenes = {}
    for di, d in enumerate(docs):
        r = rows[pair[di]]
        seq, fr = d["scene_id"], d["frame_number"]
        w, h = d["metadata"]["width"], d["metadata"]["height"]
        sdir = DIR / seq
        sdir.mkdir(exist_ok=True)
        (sdir / f"frame{fr:06d}.jpg").write_bytes(r["bytes"])
        boxes = []
        for o in d["detections"]:
            lbl = o.get("label")
            if lbl not in NAMES:
                continue
            bx, by, bw, bh = o["bounding_box"]
            boxes.append([NAMES.index(lbl), bx * w, by * h, (bx + bw) * w, (by + bh) * h])
        scenes.setdefault(seq, {})[fr] = {"wh": [w, h], "boxes": boxes}
    for seq, frames in scenes.items():
        (DIR / seq / "gt.json").write_text(json.dumps(frames))
        print(f"{seq}: {len(frames)} кадров")
    print("OK, сцен:", len(scenes))


if __name__ == "__main__":
    main()
