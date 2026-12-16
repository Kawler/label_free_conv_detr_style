# Related-work search protocol and priority table

## Protocol

- Initial search: 07.12.2026; re-run on 09.12.2026 and 10.12.2026 during the internal
  review rounds preceding submission.
- Sources: arXiv (cs.CV, cs.CL, cs.LG), Google Scholar, Semantic Scholar.
- Keywords / tracked works: hybrid attention distillation; linearizing pretrained
  transformers; Gated DeltaNet; KDA (Kimi Delta Attention); label-free / free-label
  detector conversion; DETR AIFI replacement; linear-attention object detection;
  recurrent state streaming video; StreamPETR; LoLCATs; Mamba in the Llama; LAWCAT;
  event-camera linear-attention detection (SSLA-Det).
- Inclusion criteria: work that (a) converts a *pretrained* model to linear/hybrid
  attention, (b) targets *detection*, or (c) treats the recurrent state as an
  inference-time resource in video.

## Priority table

| Work | Date | What it does | What it does NOT do |
|---|---|---|---|
| **DiD** (arXiv 2608.22368) | Aug 2026 | Free-label conversion of a pretrained detector with a ViT backbone to *purely linear* attention; distills interface tensors (backbone outputs for a fixed head); DOTA-v1.5; 87 min on 4 GPUs; inference -62 % latency, -49 % memory | hybrid (softmax-containing) attention, video, DETR encoders, quantization |
| **ET** (arXiv 2611.31770) | 24.11.2026 | Conversion to *hybrid* attention: exact local softmax + shared key + global linear correction + gate; new parameters calibrated by least squares (ALS) on a few thousand *unlabeled* images, gradient-free; DeiT-S/B within 0.25 pp of the teacher; SD3.5 in 0.73 A100*h | detection (classification and generation only), video |
| **HALO/HypeNet** (arXiv 2601.22156) | Jan 2026 | Distills an LLM (Qwen3) into an RNN+attention hybrid using 2.3 B tokens (< 0.01 % of pretraining) | vision |
| Taylor-Calibrate (arXiv 2606.16429), Copy-the-Same-Distill-the-Difference (arXiv 2609.35745), Linearizing ViT with TTT (arXiv 2605.02772) | 2026 | Initialize linear ViTs from softmax weights | detectors with a fixed prediction head |
| **GTR** (arXiv 2609.26590) | Sep 2026 | GLA + 1:2 softmax layers for dense prediction, trained from scratch | conversion of pretrained detectors |
| DETR variants replacing AIFI: PEC-DETR (ELRA), UAV-DETR (SWSA-IFI), HAL-DETR, Le-DETR (arXiv 2602.21010) | 2026 | Replace the encoder with their own mechanism, but *train from scratch* | conversion of pretrained weights |
| DeltaS (arXiv 2609.27470), StreamTTT (arXiv 2608.13416), Spool (arXiv 2611.23228) | 2026 | Recurrent linear-attention state as memory in *streaming video* (VLM/LLM) | pure detectors |
| ReHyAt (CVPR 2026) | 2026 | Recurrent hybrid attention in video diffusion | recognition |

The LLM-side conversion anchors (LoLCATs, Mamba in the Llama, LAWCAT) are discussed in
sec. 2 of the paper; none of them targets detectors.

## Conclusion

To the best of our search, no earlier work (a) converts a pretrained DETR-family encoder
to hybrid attention without labels, (b) isolates slot-to-object assignment drift as a
causal failure mechanism of head-output distillation, or (c) reports an
intervention-verified inert recurrent state in a converted detector.
