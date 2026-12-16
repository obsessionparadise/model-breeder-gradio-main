"""Shared builders for tiny synthetic SD-style checkpoints (a few KB each)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from safetensors.torch import save_file

T = 'cond_stage_model.transformer.text_model.'
KEYS = {
    T + 'embeddings.w': (8, 4),
    'model.diffusion_model.input_blocks.1.0.weight': (4, 4),
    'model.diffusion_model.input_blocks.4.1.weight': (4, 4),
    'model.diffusion_model.middle_block.1.weight': (4, 4),
    'model.diffusion_model.output_blocks.3.1.weight': (4, 4),
    'first_stage_model.encoder.conv.weight': (4, 4),
}


def make_ckpt(path, seed=0, dtype=torch.float16, nan_key=None, with_vae=True, metadata=None):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, shp in KEYS.items():
        if k.startswith('first_stage_model.') and not with_vae:
            continue
        sd[k] = torch.randn(shp, generator=g).to(dtype)
    sd[T + 'embeddings.position_ids'] = torch.arange(8, dtype=torch.int64).reshape(1, 8)
    if nan_key:
        sd[nan_key][0, 0] = float('nan')
    save_file(sd, str(path), metadata=metadata or {})
    return sd


def noop(*_a, **_k):
    pass
