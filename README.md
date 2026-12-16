# Label-free conversion of a pretrained DETR-style detector to hybrid attention

Code, run configurations and machine-readable logs backing every number in:

> Lapukhin A.A., Ignat'yev V.D., Egoshin A.V. *Why Head-Output Distillation Fails and the
> Recurrent State Is Inert: Label-Free Conversion of Pretrained DETR-Style Detectors to
> Hybrid Attention.* Trudy ISP RAN/Proc. ISP RAS, 2026, vol. 38, issue 3 (part 4)
> (submitted; pages and DOI assigned by the editors).

Setup: RT-DETR-L (COCO-pretrained, VisDrone-fine-tuned) whose AIFI encoder block is
converted to hybrid attention - part softmax heads, part Gated DeltaNet linear-recurrence
heads - distilled only on the attention-block output of ~1000 unlabeled images. The paper's
main results are negative and mechanistic; this repository lets every claim be re-checked.

## Headline results

- Conversion is accuracy-neutral on three domains (VisDrone, UA-DETRAC, SODA-D): within
  0.45 pp of the fine-tuned teacher on stills; non-inferior on video at 640.
- Distilling the head output instead destroys the detector (mAP50 0.071 vs 0.434). A
  randomized-permutation placebo isolates a causal slot-to-object assignment-drift
  contribution (12.3 pp); even the best alignment tested stays 22.3 pp below an untrained
  weight swap.
- The converted recurrent state is inert at the default decay initialization (zeroing /
  shuffling / never-resetting change mAP by <= 0.01 pp), causally alive but
  accuracy-neutral at infinite retention, and a negative scene-noise-level trend after
  clip training - which the structure of the clip objective predicts (the teacher is
  stateless).
- Measured cost model: no desktop-GPU latency win (the converted block is 1.45-2.42 % of
  FLOPs); the O(1) state pays at 4096 tokens against an out-of-memory naive buffer and on
  edge CPU; every mobile GPU/NPU path tested fails on DETR-class graphs.

## Repository map

| Path | Contents |
|---|---|
| `scripts/` | every experiment, evaluation, export and statistics script |
| `configs/` | run-grid configurations |
| `results/` | machine-readable logs (`*.jsonl`) and statistics summaries (`*.md`) |
| `PRIORITY.md` | related-work search protocol and the full priority table |

## Where each paper number comes from

| Paper item | File |
|---|---|
| Table 3 (stills grid, g_init sweep, data scaling) | `results/eval.jsonl` |
| Tables 4-5 (state modes and interventions; macro CIs) | `results/video.jsonl`, `results/stats_video.md` |
| Table 6 (assignment drift under feature noise) | `results/assignment_drift.jsonl` |
| Table 7 (head-interface causal ladder) | `results/eval.jsonl` (`head_rand`, `head_idxm`, `head_match`, `head_raw`; stock-model: `stock_*`) |
| Table 8 (cost at 4096 tokens) | `results/bench_4k*.jsonl`, `results/attn_scaling*.jsonl`, `results/eval_4k*.jsonl` |
| Table 9 (edge runtimes and accelerators) | `results/tablet_bench.jsonl` |
| Sec. 5.1 COCO | `results/coco.jsonl`, `results/coco_maxdets.jsonl` |
| Sec. 5.2 UA-DETRAC | `results/video.jsonl` (`detrac_*` tags) |
| Sec. 5.2 and Appendix A SODA-D | `results/soda.jsonl`, `results/soda_pc.jsonl` |
| Sec. 3.1 gate audit | `results/gate_audit.json` |
| Sec. 4 seed variance | `results/stats_reps.md` |
| Figures 1-3 | `scripts/make_figs_isp.py` reading `results/{video,eval,assignment_drift}.jsonl` |

## Data

Place datasets under `./data/` (`configs/visdrone.yaml` points to `./data/VisDrone`):

- VisDrone-DET and VisDrone-MOT val - <https://github.com/VisDrone/VisDrone-Dataset>
  (MOT val unpacked via the HF mirror by `scripts/get_mot_val.py`);
- UA-DETRAC - <https://tracker.ai.xjtu.edu.cn/> (`scripts/prep_detrac.py`);
- SODA-D (SSLAD-2D annotations) - <https://github.com/songwh/SODA> (`scripts/eval_soda.py`).

Teacher initialization: `rtdetr-l.pt` from ultralytics; the fine-tuned teacher is rebuilt
by `scripts/fine_tune_teacher.py` (weights are not redistributed here).

## Environment

Python 3.12; PyTorch 2.x (ROCm build; Radeon VII gfx906 and RX 7900 XTX gfx1100);
ultralytics 8.4.191; flash-linear-attention (fla) Triton kernels; pycocotools; onnx.
Edge section: OnePlus Pad 2 (SM8650), LiteRT 2.3.2 + Qualcomm QNN plugin 0.1.0,
ExecuTorch 1.5.1. See `requirements.txt`.

## Reproduce

1. `python scripts/fine_tune_teacher.py` - fine-tuned teacher.
2. `python scripts/run_grid.py --cfg configs/grid_ft640.yaml` (or `scripts/run_h*.sh`) -
   conversion grid, head ladder, g20 retention probe.
3. `bash scripts/run_video.sh` - video pilot; `python scripts/stats_video.py` - per-scene
   bootstrap CIs.
4. `python scripts/clip_adapt.py` - clip training with state in the graph (UA-DETRAC).
5. `python scripts/assignment_drift.py` - drift table (paper Table 6).
6. `python scripts/bench_4k.py`, `scripts/attn_scaling_bench.py`, `scripts/eval_4k.py` -
   cost model at 4096 tokens.
7. `python scripts/gdn_export.py`, `scripts/gdn_litert.py`, `scripts/quant_fp16.py` -
   ONNX/TFLite export with the dead-TopK patch; tablet-side runs are described in the
   paper (logs in `results/tablet_bench.jsonl`).
8. `python scripts/make_figs_isp.py`, `scripts/summarize.py` - figures and tables.

## Notes

- Prorun seeds differ only by shuffle order; the teacher is a single fine-tune
  (limitation stated in the paper).
- License: to be chosen by the authors (the paper itself will appear under CC-BY per
  journal policy).
