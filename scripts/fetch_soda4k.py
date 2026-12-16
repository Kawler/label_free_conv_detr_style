"""выборка настоящих 4K-кадров из HF-зеркала SODA-D без скачивания 27 ГБ.

Зеркало zz94/SODA-D/Images.zip – deflate-записи; локальные заголовки лежат
последовательно, поэтому любую картинку можно вытащить двумя HTTP Range-запросами
(лок.заголовок + данные) и распаковать zlib. Берём равномерную выборку --n кадров.
Это НЕVAL-набор (без разметки) – годится только на стоимость (латентность/VRAM),
не на mAP.

Запуск: python scripts/fetch_soda4k.py [--n 300]
"""
from __future__ import annotations
import argparse, struct, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "data" / "SODA-D" / "unlabel4k"
REPO, FNAME = "zz94/SODA-D", "Images.zip"

def central_dir(url):
    size = int(requests.head(url, allow_redirects=True).headers["Content-Length"])

    def rng(a, b):
        return requests.get(url, headers={"Range": f"bytes={a}-{b}"}, allow_redirects=True).content

    tail = rng(size - 4_000_000, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    loc = tail.rfind(b"PK\x06\x07", 0, i)
    e64 = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
    z = rng(e64, e64 + 120)
    cnt = struct.unpack("<Q", z[32:40])[0]
    cd_size, cd_off = struct.unpack("<Q", z[40:48])[0], struct.unpack("<Q", z[48:56])[0]
    cd = rng(cd_off, cd_off + cd_size - 1)
    entries, off = [], 0
    for _ in range(cnt):
        if cd[off:off + 4] != b"PK\x01\x02":
            break
        method = struct.unpack("<H", cd[off + 10:off + 12])[0]
        csize = struct.unpack("<I", cd[off + 20:off + 24])[0]
        nlen, elen, clen = struct.unpack("<HHH", cd[off + 28:off + 34])
        lho = struct.unpack("<I", cd[off + 42:off + 46])[0]
        name = cd[off + 46:off + 46 + nlen].decode()
        extra = cd[off + 46 + nlen:off + 46 + nlen + elen]
        z64, p = None, 0
        while p + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[p:p + 4])
            if hid == 0x0001:
                z64 = struct.unpack("<" + "Q" * (hsz // 8), extra[p + 4:p + 4 + hsz])
                break
            p += 4 + hsz
        if z64:
            i = 0
            if csize == 0xFFFFFFFF and i < len(z64):
                csize = z64[i]; i += 1
            if struct.unpack("<I", cd[off + 24:off + 28])[0] == 0xFFFFFFFF and i < len(z64):
                i += 1
            if lho == 0xFFFFFFFF and i < len(z64):
                lho = z64[i]
        entries.append((name, method, csize, lho))
        off += 46 + nlen + elen + clen
    return url, entries

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    url, entries = central_dir(hf_hub_url(REPO, FNAME, repo_type="dataset"))
    print("записей в зипе:", len(entries))
    step = max(1, len(entries) // args.n)
    picked = entries[::step][:args.n]

    def fetch(e):
        name, method, csize, lho = e
        dst = OUT / name
        if dst.exists():
            return "skip"
        try:
            lh = requests.get(url, headers={"Range": f"bytes={lho}-{lho + 99}"},
                              allow_redirects=True).content
            nl, el = struct.unpack("<HH", lh[26:30])
            start = lho + 30 + nl + el
            data = requests.get(url, headers={"Range": f"bytes={start}-{start + csize - 1}"},
                                allow_redirects=True).content
            if method == 8:
                data = zlib.decompress(data, -15)
            dst.write_bytes(data)
            return "ok"
        except Exception:
            dst.unlink(missing_ok=True)
            return "bad"

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(fetch, picked))
    print("скачано:", res.count("ok"), "| уже было:", res.count("skip"), "| сбойных:", res.count("bad"))
    from PIL import Image
    im = Image.open(next(OUT.glob("*.jpg")))
    print("пример:", im.filename, im.size)


if __name__ == "__main__":
    main()
