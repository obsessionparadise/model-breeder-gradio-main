"""Tiny but REAL Krea 2 / Z-Image / Anima models, built from the installed diffusers classes (random weights).

``diffusers_state(arch)`` is exactly what diffusers names the tensors. ``original_state(arch)`` converts that to the
single-file ("original" / ComfyUI) layout with an inverse written here; tests/test_dit.py proves the inverse is right by
running the OFFICIAL diffusers converter on it and loading the result into the real model with strict=True.
"""
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def build(arch):
    from diffusers import CosmosTransformer3DModel, Krea2Transformer2DModel, ZImageTransformer2DModel
    torch.manual_seed(0)
    if arch == 'krea2':
        return Krea2Transformer2DModel(in_channels=8, num_layers=4, attention_head_dim=8, num_attention_heads=4, num_key_value_heads=2,
                                       intermediate_size=64, timestep_embed_dim=16, text_hidden_dim=24, num_text_layers=3,
                                       text_num_attention_heads=2, text_num_key_value_heads=2, text_intermediate_size=32,
                                       num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=(2, 2, 4))
    if arch == 'zimage':
        return ZImageTransformer2DModel(dim=32, n_layers=4, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=16,
                                        axes_dims=[2, 2, 4], axes_lens=[128, 16, 16], in_channels=4)
    if arch == 'anima':
        return CosmosTransformer3DModel(in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=32, num_layers=4,
                                        text_embed_dim=16, adaln_lora_dim=8, max_size=(4, 8, 8), extra_pos_embed_type=None,
                                        encoder_hidden_states_channels=16)
    raise ValueError(arch)


def diffusers_state(arch):
    return {k: v.clone() for k, v in build(arch).state_dict().items()}


def original_state(arch, prefix=''):
    import dit
    sd = diffusers_state(arch)
    out = {}
    for k, v in sd.items():
        if arch == 'zimage':
            nk = k
            nk = nk.replace('all_x_embedder.2-1.', 'x_embedder.').replace('all_final_layer.2-1.', 'final_layer.')
            nk = nk.replace('.attention.norm_q.', '.attention.q_norm.').replace('.attention.norm_k.', '.attention.k_norm.')
            nk = re.sub(r'\.attention\.to_out\.0\.', '.attention.out.', nk)
            m = re.match(r'(.*\.attention)\.to_([qkv])\.weight$', nk)
            if m:
                if m.group(2) == 'q':
                    base = m.group(1)
                    out[prefix + base + '.qkv.weight'] = torch.cat([sd[k], sd[k.replace('to_q', 'to_k')], sd[k.replace('to_q', 'to_v')]], 0)
                continue
            out[prefix + nk] = v
        elif arch == 'krea2':
            nk = dit._invert_simple('krea2', k)
            nk = nk.replace('.attn.norm_q.weight', '.attn.qknorm.qnorm.scale').replace('.attn.norm_k.weight', '.attn.qknorm.knorm.scale')
            nk = re.sub(r'(blocks\.\d+|layerwise_blocks\.\d+|refiner_blocks\.\d+)\.norm1\.weight', r'\1.prenorm.scale', nk)
            nk = re.sub(r'(blocks\.\d+|layerwise_blocks\.\d+|refiner_blocks\.\d+)\.norm2\.weight', r'\1.postnorm.scale', nk)
            nk = nk.replace('txt_in.norm.weight', 'txtmlp.0.scale')
            nk = nk.replace('final_layer.norm.weight', 'last.norm.scale')
            if nk.endswith('.scale_shift_table'):
                nk = nk.replace('final_layer.scale_shift_table', 'last.modulation.lin')
                nk = re.sub(r'(blocks\.\d+)\.scale_shift_table', r'\1.mod.lin', nk)
                if '.mod.lin' in nk:
                    v = v.reshape(-1)
            nk = nk.replace('txtmlp.1.weight', 'txtmlp.1.weight')
            out[prefix + nk] = v
        else:
            out[prefix + dit._invert_simple('anima', k)] = v
    return out
