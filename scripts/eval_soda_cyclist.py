from __future__ import annotations
import json, os, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'scripts'))
SODA = HERE / 'data' / 'SODA-D' / 'SSLAD-2D' / 'labeled'
FT = HERE / 'runs' / 'teacher_ft_visdrone' / 'weights' / 'best.pt'
PRED_CACHE = Path('tmp/soda_preds')
VD2PC4 = {0: 1, 1: 1, 2: 2, 3: 3, 4: 3, 8: 3, 5: 4}
SD2PC4 = {1: 1, 2: 2, 3: 3, 4: 4}
PC4 = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
MODELS = [('soda4c_teacher_640', None, 640), ('soda4c_mix05_640', 'runs/ft6_mix05_full/student.pt', 640), ('soda4c_teacher_1280', None, 1280), ('soda4c_mix05_1280', 'runs/ft6_mix05_full/student.pt', 1280)]

def build_coco_gt():
    d = json.loads((SODA / 'annotations' / 'instance_val.json').read_text())
    names = PC4
    imgs = [{'id': im['id'], 'file_name': im['file_name'], 'width': im['width'], 'height': im['height']} for im in d['images']]
    anns = [{'id': a['id'], 'image_id': a['image_id'], 'category_id': SD2PC4[a['category_id']], 'bbox': a['bbox'], 'area': a['area'], 'iscrowd': 0} for a in d['annotations'] if a['category_id'] in SD2PC4]
    return {'images': imgs, 'annotations': anns, 'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(names)]}

def predict(model, imgsz, gt, device='cuda'):
    from PIL import Image
    from ultralytics.data.augment import LetterBox
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False)
    preds = []
    for im in gt['images']:
        arr = np.asarray(Image.open(SODA / 'val' / im['file_name']).convert('RGB'))[:, :, ::-1]
        out = lb({'img': arr})['img']
        W, H = (im['width'], im['height'])
        sc = imgsz / max(W, H)
        dx, dy = ((imgsz - W * sc) / 2, (imgsz - H * sc) / 2)
        t = torch.from_numpy(np.ascontiguousarray(out[:, :, ::-1].copy())).permute(2, 0, 1).float().div_(255.0)[None]
        if device == 'cuda':
            t = t.to('cuda')
        with torch.no_grad():
            if device == 'cuda':
                with torch.autocast('cuda', dtype=torch.float16):
                    d = model(t)[0][0].float().cpu().numpy()
            else:
                d = model(t)[0][0].float().cpu().numpy()
        d = d[d[:, 4] > 0.001]
        for cx, cy, bw, bh, cf, cl in d:
            sup = VD2PC4.get(int(cl))
            if sup is None:
                continue
            x = (cx * imgsz - bw * imgsz / 2 - dx) / sc
            y = (cy * imgsz - bh * imgsz / 2 - dy) / sc
            preds.append({'image_id': im['id'], 'category_id': sup, 'bbox': [float(x), float(y), float(bw * imgsz / sc), float(bh * imgsz / sc)], 'score': float(cf)})
    return preds

def main():
    device = 'cpu' if os.environ.get('CPU_DEVICE') else 'cuda'
    gt = build_coco_gt()
    res = HERE / 'results' / 'soda_pc4.jsonl'
    done = {json.loads(l)['tag'] for l in open(res)} if res.exists() else set()
    PRED_CACHE.mkdir(parents=True, exist_ok=True)
    from ultralytics import RTDETR
    from gdn_patch import patch_rtdetr_aifi
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    print('GT: картинок', len(gt['images']), 'аннотаций', len(gt['annotations']), flush=True)
    for cat in PC4:
        n = sum((1 for a in gt['annotations'] if gt['categories'][a['category_id'] - 1]['name'] == cat))
        print(f'  GT {cat}: {n}')
    cd = COCO()
    cd.dataset = gt
    cd.createIndex()
    for tag, ckpt, imgsz in MODELS:
        if tag in done:
            print('[SKIP]', tag)
            continue
        cache = PRED_CACHE / f'preds_{tag}.json'
        if cache.exists():
            preds = json.loads(cache.read_text())
        else:
            model = RTDETR(str(FT)).model
            if device == 'cuda':
                model = model.cuda().eval()
            else:
                model = model.eval()
            if ckpt:
                patch_rtdetr_aifi(model, mix_softmax=0.5, kernel='gdn')
                st = torch.load(HERE / ckpt, map_location='cpu', weights_only=False)
                model.load_state_dict(st['model'], strict=False)
            preds = predict(model, imgsz, gt, device)
            cache.write_text(json.dumps(preds))
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()
        rec = {'tag': tag, 'imgsz': imgsz, 'n_det': len(preds)}
        for i, nm in enumerate(PC4):
            ev = COCOeval(cd, cd.loadRes(preds), 'bbox')
            ev.params.catIds = [i + 1]
            ev.params.maxDets = [10, 100, 300]
            ev.evaluate()
            ev.accumulate()
            with __import__('contextlib').redirect_stdout(__import__('io').StringIO()):
                ev.summarize()
            rec[f'AP50_{nm}'] = round(ev.stats[1], 4)
        rec['AP50'] = round(float(np.mean([rec[f'AP50_{nm}'] for nm in PC4])), 4)
        with open(res, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('SODA4C', json.dumps(rec), flush=True)
if __name__ == '__main__':
    main()
