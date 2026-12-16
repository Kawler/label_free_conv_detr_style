"""последовательный раннер сетки конфигураций (дистилляция + оценка).

Принципы (те же, что у автономного XTX-раннера):
- идемпотентность: завершённые ячейки пропускаются по grid_status.jsonl/eval.jsonl;
- изоляция: каждая ячейка – отдельный процесс с таймаутом; сбой != падение сетки;
- ретраи: до 2 на ячейку с бэк-оффом; после исчерпания – статус failed, идём дальше;
- append-only статус-лог с timestamp, git-коммитом и хэшем конфига ячейки.

Запуск: python scripts/run_grid.py --grid configs/grid_pilot.yaml
(на VII: HIP_VISIBLE_DEVICES=1)
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PY = sys.executable

def sh(cmd: list[str], timeout: int) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=HERE, timeout=timeout, capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"

def git_hash() -> str:
    code, tail = sh(["git", "rev-parse", "--short", "HEAD"], 10)
    return tail.strip() if code == 0 else "nogit"

def is_gpu_fault(code: int, tail: str) -> bool:
    """Сбой железа/драйвера (не логический баг): HSA-аборты, faults, SIGABRT/SIGSEGV."""
    return code in (134, 139) or "HSA_STATUS" in tail or "Memory access fault" in tail

def done_tags(status_file: Path) -> set[str]:
    tags = set()
    if status_file.exists():
        for line in status_file.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("status") == "done":
                    tags.add(r["cell"])
            except json.JSONDecodeError:
                continue
    return tags

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--skip-distill", action="store_true", help="только оценка готовых чекпоинтов")
    args = ap.parse_args()
    import yaml
    grid = yaml.safe_load((HERE / args.grid).read_text())
    status_file = HERE / "results" / "grid_status.jsonl"
    status_file.parent.mkdir(exist_ok=True)
    done = done_tags(status_file)

    def status(cell, st, note=""):
        rec = {"cell": cell, "status": st, "note": note[:300], "t": time.strftime("%F %T"),
               "git": git_hash(), "grid": args.grid}
        with open(status_file, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{st.upper()}] {cell} {note[:200]}", flush=True)

    gpu_faults = 0
    for cell in grid["cells"]:
        name = cell["name"]
        if name in done:
            print(f"[SKIP] {name}", flush=True)
            continue
        imgsz = cell.get("imgsz", 640)
        distill_cmd = [PY, "scripts/distill_aifi.py", "--name", name,
                       "--mix", str(cell["mix"]), "--kernel", cell["kernel"],
                       "--targets", cell.get("targets", "aifi"), "--imgsz", str(imgsz),
                       "--epochs", str(cell.get("epochs", 2)),
                       "--limit", str(cell.get("limit", 1000)),
                       "--batch", str(cell.get("batch", 1)),
                       "--accum", str(cell.get("accum", 2))]
        for flag in ("lr", "topk", "bg_w", "limit", "interface"):
            if cell.get(flag) is not None:
                distill_cmd += [f"--{flag.replace('_', '-')}", str(cell[flag])]
        if cell.get("teacher"):
            distill_cmd += ["--teacher", str(cell["teacher"])]
        if cell.get("gates_only"):
            distill_cmd += ["--gates-only"]
        if cell.get("seed") is not None:
            distill_cmd += ["--seed", str(cell["seed"])]
        eval_cmd = [PY, "scripts/eval_model.py", "--tag", name, "--imgsz", str(imgsz),
                    "--mix", str(cell["mix"]), "--kernel", cell["kernel"],
                    "--student-ckpt", str(HERE / "runs" / name / "student.pt")]
        if cell.get("teacher"):
            eval_cmd += ["--teacher", str(cell["teacher"])]
        ok = False
        for attempt in range(3):
            if not args.skip_distill:
                code, tail = sh(distill_cmd, timeout=cell.get("timeout_distill_s", 7200))
                if code != 0:
                    status(name, f"retry{attempt + 1}", f"distill rc={code}: {tail[-200:]}")
                    gpu_faults += int(is_gpu_fault(code, tail))
                    time.sleep(30 * (attempt + 1))
                    continue
            code, tail = sh(eval_cmd, timeout=cell.get("timeout_eval_s", 1800))
            if code == 0:
                ok = True
                gpu_faults = 0
                break
            status(name, f"retry{attempt + 1}", f"eval rc={code}: {tail[-200:]}")
            gpu_faults += int(is_gpu_fault(code, tail))
            time.sleep(30 * (attempt + 1))
        status(name, "done" if ok else "failed")
        if gpu_faults >= 2:
            print("GRID STOPPED: GPU_FAULT (2 подряд GPU-сбоя)", flush=True)
            break
    print("GRID FINISHED", flush=True)

if __name__ == "__main__":
    main()
