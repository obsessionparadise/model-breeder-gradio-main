"""Tiny but REAL generator parts (random weights) written in the single-file layouts people download: the model file in
the ComfyUI naming, the text encoder with 'model.' names, the VAE in the LDM (Flux) or Wan (Qwen-Image) naming."""
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _dit_fixtures as fx
import local_parts

VOCAB = 151936                      # the bundled tokenizer's ids must fit
TINY_HIDDEN = {'qwen3_4b': 16, 'qwen3vl_4b': 24, 'qwen3_06b': 20}


def shrink_te_sizes():
    """Real encoders are told apart by width; teach the loader the stand-ins' widths. Returns an undo function."""
    old = dict(local_parts.TE_HIDDEN)
    local_parts.TE_HIDDEN.update(TINY_HIDDEN)
    return lambda: local_parts.TE_HIDDEN.update(old)


def _save(sd, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, str(path))
    return path


def text_encoder(arch, path):
    from transformers import Qwen3Config, Qwen3Model, Qwen3VLConfig, Qwen3VLModel
    torch.manual_seed(1)
    if arch == 'krea2':
        cfg = Qwen3VLConfig(
            text_config=dict(vocab_size=VOCAB, hidden_size=24, intermediate_size=32, num_hidden_layers=9,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                             rope_parameters={'rope_type': 'default', 'rope_theta': 5e6, 'mrope_section': [4, 2, 2],
                                              'mrope_interleaved': True}),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=16, num_heads=2, out_hidden_size=24,
                               patch_size=4, deepstack_visual_indexes=[0], num_position_embeddings=16))
        model = Qwen3VLModel(cfg)
        sd = {(k if k.startswith('visual.') else 'model.' + k.removeprefix('language_model.')): v
              for k, v in model.state_dict().items()}
    else:
        hidden = 16 if arch == 'zimage' else 20
        model = Qwen3Model(Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=32, num_hidden_layers=3,
                                       num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                       max_position_embeddings=2048))
        sd = {'model.' + k: v for k, v in model.state_dict().items()}
    return _save(sd, path), model


def flux_vae(path):
    import diffusers
    torch.manual_seed(2)
    vae = diffusers.AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 16),
                                  down_block_types=('DownEncoderBlock2D',) * 2, up_block_types=('UpDecoderBlock2D',) * 2,
                                  layers_per_block=1, norm_num_groups=4, use_quant_conv=False,
                                  use_post_quant_conv=False)
    levels, sd = 2, {}
    for k, v in vae.state_dict().items():
        n = k.replace('conv_norm_out', 'norm_out')
        n = re.sub(r'down_blocks\.(\d+)\.resnets\.(\d+)', r'down.\1.block.\2', n)
        n = re.sub(r'down_blocks\.(\d+)\.downsamplers\.0', r'down.\1.downsample', n)
        n = re.sub(r'up_blocks\.(\d+)\.resnets\.(\d+)', lambda m: f'up.{levels - 1 - int(m[1])}.block.{m[2]}', n)
        n = re.sub(r'up_blocks\.(\d+)\.upsamplers\.0', lambda m: f'up.{levels - 1 - int(m[1])}.upsample', n)
        n = n.replace('mid_block.resnets.0', 'mid.block_1').replace('mid_block.resnets.1', 'mid.block_2')
        n = n.replace('conv_shortcut', 'nin_shortcut')
        if 'mid_block.attentions.0' in n:
            n = n.replace('mid_block.attentions.0', 'mid.attn_1').replace('group_norm', 'norm').replace('to_q', 'q')
            n = n.replace('to_k', 'k').replace('to_v', 'v').replace('to_out.0', 'proj_out')
            if v.ndim == 2:
                v = v[:, :, None, None]
        sd[n] = v
    return _save(sd, path), vae


def _wan_name(k, z_quant=True):
    """diffusers AutoencoderKLQwenImage name -> Wan 2.1 name (the module tree of ComfyUI's comfy/ldm/wan/vae.py)."""
    res = {'norm1': 'residual.0', 'conv1': 'residual.2', 'norm2': 'residual.3', 'conv2': 'residual.6',
           'conv_shortcut': 'shortcut'}

    def block(rest):
        head, _, tail = rest.partition('.')
        return f'{res[head]}.{tail}' if head in res else rest

    if k.startswith('quant_conv.'):
        return 'conv1.' + k.split('.', 1)[1]
    if k.startswith('post_quant_conv.'):
        return 'conv2.' + k.split('.', 1)[1]
    part, rest = k.split('.', 1)
    if rest.startswith('conv_in.'):
        return f'{part}.conv1.{rest[8:]}'
    if rest.startswith('norm_out.'):
        return f'{part}.head.0.{rest[9:]}'
    if rest.startswith('conv_out.'):
        return f'{part}.head.2.{rest[9:]}'
    m = re.match(r'mid_block\.resnets\.(\d)\.(.*)', rest)
    if m:
        return f'{part}.middle.{int(m[1]) * 2}.{block(m[2])}'
    if rest.startswith('mid_block.attentions.0.'):
        return f'{part}.middle.1.{rest[23:]}'
    m = re.match(r'down_blocks\.(\d+)\.(.*)', rest)
    if m:
        return f'{part}.downsamples.{m[1]}.{block(m[2])}'
    m = re.match(r'up_blocks\.(\d+)\.resnets\.(\d+)\.(.*)', rest)
    if m:                                    # flat list: 3 residual blocks, then the resample, per level
        return f'{part}.upsamples.{int(m[1]) * 4 + int(m[2])}.{block(m[3])}'
    m = re.match(r'up_blocks\.(\d+)\.upsamplers\.0\.(.*)', rest)
    if m:
        return f'{part}.upsamples.{int(m[1]) * 4 + 3}.{m[2]}'
    raise ValueError(k)


def qwen_vae(path, z):
    """Same shape of network as the real Qwen-Image VAE (4 levels, 2 residual blocks), only very narrow."""
    import diffusers
    torch.manual_seed(2)
    vae = diffusers.AutoencoderKLQwenImage(base_dim=8, z_dim=z, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                           temperal_downsample=[False, True, True], latents_mean=[0.0] * z,
                                           latents_std=[1.0] * z)
    return _save({_wan_name(k): v for k, v in vae.state_dict().items()}, path), vae


def model_file(arch, path):
    torch.manual_seed(0)
    if arch != 'anima':
        sd = fx.original_state(arch, 'model.diffusion_model.')
        reference = fx.build(arch)
        return _save(sd, path), reference, None
    import diffusers
    sd = {}
    for k, v in fx.original_state('anima').items():
        k = k.replace('patch_embed.proj.', 'x_embedder.proj.1.').replace('time_embed.t_embedder.', 't_embedder.1.')
        sd['net.' + k.replace('time_embed.norm.', 't_embedding_norm.')] = v
    reference = fx.build('anima')
    torch.manual_seed(3)
    adapter = diffusers.AnimaTextConditioner(source_dim=20, target_dim=16, model_dim=16, num_layers=2,
                                             num_attention_heads=2, target_vocab_size=32128, min_sequence_length=16)
    sd.update({'net.llm_adapter.' + k: v for k, v in adapter.state_dict().items()})
    return _save(sd, path), reference, adapter


def parts(arch, folder):
    """-> (paths {'model','te','vae'}, reference modules {'transformer','text_encoder','vae','adapter'})"""
    folder = Path(folder)
    m, tr, adapter = model_file(arch, folder / f'{arch}.safetensors')
    t, te = text_encoder(arch, folder / f'{arch}_te.safetensors')
    if arch == 'zimage':
        v, vae = flux_vae(folder / 'ae.safetensors')
    else:
        v, vae = qwen_vae(folder / f'{arch}_vae.safetensors', 2 if arch == 'krea2' else 4)
    return ({'model': m, 'te': t, 'vae': v},
            {'transformer': tr, 'text_encoder': te, 'vae': vae, 'adapter': adapter})
