"""Load a trusted local checkpoint and exercise its inference interface on CPU."""

import argparse
import sys
from pathlib import Path

import torch

from quant_runtime import MODEL_NAMES, ROOT


INPUT_SHAPES = {'one': (889, 31), 'two': (889, 31), 'three': (31, 127),
                'seven': (31, 127), 'zero': (3, 7)}
OUTPUT_SHAPES = {'one': ((1, 128, 3), (1, 1, 5)),
                 'two': ((1, 128, 3), (1, 3, 1)),
                 'three': ((1, 1, 3), (1, 1, 3)),
                 'seven': ((1, 3, 3),),
                 'zero': ((1, 1, 1),)}


def check_checkpoint(name, path):
    sys.path[:0] = [str(ROOT / name), str(ROOT / 'one')]
    torch.set_num_threads(1)
    model = torch.load(path, map_location='cpu', weights_only=False).eval()
    with torch.inference_mode():
        output = model(torch.zeros((1, *INPUT_SHAPES[name])))
    outputs = (output,) if isinstance(output, torch.Tensor) else tuple(output)
    shapes = tuple(tuple(item.shape) for item in outputs)
    if shapes != OUTPUT_SHAPES[name] or not all(torch.isfinite(item).all().item() for item in outputs):
        raise ValueError(f'{name} 推理输出异常，形状为 {shapes}')
    print(f'{name} CPU 推理通过 {shapes}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=MODEL_NAMES)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    check_checkpoint(args.name, args.path)
