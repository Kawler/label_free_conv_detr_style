"""Weight-only fp16 (ai_edge_quantizer FLOAT_CASTING) для tflite-графа.

Тот же путь (123.6->62.8 МБ), но на
патченном ff4-графе: их fp16 был на unfixed хед и падал с No memHandle,
комбинация ff4+fp16 решающая для стены DMA 1100 на HTP.
"""
import sys
from pathlib import Path

from ai_edge_quantizer import Quantizer
from ai_edge_quantizer.algorithm_manager import AlgorithmName
from ai_edge_quantizer import qtyping

def quant(src: str, dst: str):
    q = Quantizer(float_model=src)
    q.add_weight_only_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        num_bits=16,
        algorithm_key=AlgorithmName.FLOAT_CASTING,
    )
    q.quantize(serialize_to_path=dst)
    a, b = Path(src).stat().st_size, Path(dst).stat().st_size
    print(f"{src} ({a/1e6:.1f} МБ) -> {dst} ({b/1e6:.1f} МБ)")

if __name__ == "__main__":
    quant(sys.argv[1], sys.argv[2])
