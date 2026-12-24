"""Build Z-Image / Krea 2 / Anima generators from the user's own files (added in v3.1). Nothing here goes online.

A generator needs three files: the model (transformer), its text encoder and its VAE. None of them carries a config, so
every size (layers, heads, widths) is read from the tensor shapes in the file itself; only the settings that are not
visible in any shape (rope base, sampling shift, ...) are written down here, per model. Tokenizers are the one thing a
weight file can never contain, so the app ships them (see tokenizers/NOTICE.md).
"""
from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from safetensors import safe_open

import dit

TOKENIZER_DIR = Path(__file__).resolve().parent / 'tokenizers'

# What each architecture needs, in words a user can match to a downloaded file name.
NEEDS = {
    'zimage': {'te': 'qwen3_4b', 'vae': 'flux', 'te_name': 'Qwen3-4B (qwen_3_4b.safetensors)',
               'vae_name': 'Flux / Z-Image VAE (ae.safetensors)'},
    'krea2': {'te': 'qwen3vl_4b', 'vae': 'qwen', 'te_name': 'Qwen3-VL-4B (qwen3vl_4b.safetensors)',
              'vae_name': 'Qwen-Image VAE (qwen_image_vae.safetensors)'},
    'anima': {'te': 'qwen3_06b', 'vae': 'qwen', 'te_name': 'Qwen3-0.6B (qwen_3_06b_base.safetensors)',
              'vae_name': 'Qwen-Image VAE (qwen_image_vae.safetensors)'},
}
# Hidden size of each real text encoder: this is how the Qwen3 files are told apart.
TE_HIDDEN = {'qwen3_4b': 2560, 'qwen3_06b': 1024, 'qwen3vl_4b': 2560}


# ───────────────────────────── reading files ─────────────────────────────
def part_files(path) -> List[Path]:
    """A part may be one .safetensors file or a folder holding one or several shards."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob('*.safetensors'))
        if not files:
            raise ValueError(f'No .safetensors file inside the folder {p}')
        return files
    if not p.is_file():
        raise ValueError(f'File not found: {p}')
    if p.suffix.lower() != '.safetensors':
        raise ValueError(f'{p.name}: only .safetensors files can be used (other formats can run code when opened).')
    return [p]


def part_header(path) -> dict:
    header = {}
    for f in part_files(path):
        try:
            header.update({k: v for k, v in dit.read_header(f).items() if k != '__metadata__'})
        except Exception as e:
            raise ValueError(f'{f.name} is not a readable .safetensors file (incomplete download?): {e}') from e
    return header


def part_size(path) -> int:
    return sum(f.stat().st_size for f in part_files(path))


def _load_state(path, dtype, keep=None, cancel_token=None) -> Dict[str, torch.Tensor]:
    """Tensor by tensor, so only one copy of the model is ever in RAM."""
    sd = {}
    for f in part_files(path):
        with safe_open(str(f), framework='pt', device='cpu') as h:
            for i, k in enumerate(h.keys()):
                if cancel_token is not None and i % 50 == 0:
                    cancel_token.check()
                if keep is not None and not keep(k):
                    continue
                t = h.get_tensor(k)
                sd[k] = t.to(dtype) if t.is_floating_point() else t
    return sd


def _count(keys, prefix) -> int:
    pat = re.compile(re.escape(prefix) + r'(\d+)\.')
    found = {int(m.group(1)) for m in (pat.match(k) for k in keys) if m}
    return max(found) + 1 if found else 0


def _build(factory, state, what):
    """Make the model without allocating random weights, then hand it the file's tensors."""
    from accelerate import init_empty_weights
    with init_empty_weights():
        model = factory()
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    empty = [n for n, p in model.named_parameters() if p.is_meta]
    if empty or unexpected:
        raise ValueError(f'{what} does not fit this model: {len(empty)} tensors missing (e.g. {empty[:2]}), '
                         f'{len(unexpected)} unexpected (e.g. {list(unexpected)[:2]}).')
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ───────────────────────────── recognising parts ─────────────────────────────
def te_kind_from_header(header: dict) -> Optional[str]:
    emb = next((header[k] for k in ('model.embed_tokens.weight', 'embed_tokens.weight',
                                     'model.language_model.embed_tokens.weight', 'language_model.embed_tokens.weight')
                if k in header), None)
    if emb is None or not any('self_attn.q_norm' in k for k in header):
        return None                       # not a Qwen3 family text encoder (T5, CLIP, Qwen2.5 ...)
    hidden = emb['shape'][1]
    visual = any(k.startswith(('visual.', 'model.visual.')) for k in header) \
        or any('language_model.' in k for k in header)
    for kind in (('qwen3vl_4b',) if visual else ('qwen3_4b', 'qwen3_06b')):
        if TE_HIDDEN[kind] == hidden:
            return kind
    return None                           # another size of Qwen3: none of the three models was trained with it


def vae_kind_from_header(header: dict) -> Optional[str]:
    keys = [k[len('first_stage_model.'):] if k.startswith('first_stage_model.') else k for k in header]
    ks = set(keys)
    conv_in = next((header[k] for k in ('encoder.conv1.weight', 'encoder.conv_in.weight',
                                        'first_stage_model.encoder.conv_in.weight') if k in header), None)
    if conv_in is None:
        return None
    if len(conv_in['shape']) == 5:        # video-style (3-D) convolutions: the Wan / Qwen-Image family
        return 'qwen' if ks & {'conv2.weight', 'post_quant_conv.weight'} else None
    dec = next((header[k] for k in ('decoder.conv_in.weight', 'first_stage_model.decoder.conv_in.weight')
                if k in header), None)
    return 'flux' if dec is not None else None


def kind_of(path, role: str) -> Optional[str]:
    """role = 'te' | 'vae'. Never raises; None means "not one of the files this app can use"."""
    try:
        h = part_header(path)
        return te_kind_from_header(h) if role == 'te' else vae_kind_from_header(h)
    except Exception:
        return None


def check_parts(arch: str, model_path, te_path, vae_path) -> int:
    """Header-only checks of all three files. Raises ValueError with a sentence the user can act on.
    Returns their combined size in bytes."""
    need = NEEDS[arch]
    label = dit.LABELS[arch]
    for value, what in ((model_path, 'Model file'), (te_path, 'Text encoder'), (vae_path, 'VAE')):
        if not value:
            raise ValueError(f'{label} needs three local files. Choose a {what}.')
    header = part_header(model_path)
    info = dit.detect(list(header))
    if info is None or info.arch != arch:
        found = info.label if info else 'not a Krea 2 / Z-Image / Anima file'
        raise ValueError(f'{Path(model_path).name} is {found}, but a {label} model file is needed here.')
    if arch == 'anima' and not any('llm_adapter.' in k or 'text_conditioner.' in k for k in header):
        raise ValueError(f'{Path(model_path).name} has no text adapter (llm_adapter) inside, so Anima cannot read '
                         'your prompt with it. Use the full Anima model file.')
    te_header, vae_header = part_header(te_path), part_header(vae_path)
    for path, hdr in ((model_path, header), (te_path, te_header), (vae_path, vae_header)):
        problem = dit.scaled_fp8_problem(hdr)
        if problem:
            raise ValueError(f'{Path(path).name}: {problem}')
    got = te_kind_from_header(te_header)
    if got != need['te']:
        raise ValueError(f'{Path(te_path).name} is not the text encoder {label} uses. Choose {need["te_name"]}.')
    got = vae_kind_from_header(vae_header)
    if got != need['vae']:
        raise ValueError(f'{Path(vae_path).name} is not the VAE {label} uses. Choose {need["vae_name"]}.')
    return sum(part_size(p) for p in (model_path, te_path, vae_path))


# ───────────────────────────── tokenizers ─────────────────────────────
def qwen_tokenizer():
    from transformers import Qwen2Tokenizer
    tok = Qwen2Tokenizer.from_pretrained(str(TOKENIZER_DIR / 'qwen'), local_files_only=True)
    # The Z-Image pipeline builds its prompt through a chat template; this is Qwen's "thinking" form for one user turn.
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    return tok


def t5_tokenizer():
    from transformers import T5TokenizerFast
    return T5TokenizerFast.from_pretrained(str(TOKENIZER_DIR / 't5'), local_files_only=True)


# ───────────────────────────── text encoders ─────────────────────────────
def _language_config(sd, prefix=''):
    emb = sd[prefix + 'embed_tokens.weight']
    head_dim = sd[prefix + 'layers.0.self_attn.q_norm.weight'].shape[0]
    return dict(
        vocab_size=emb.shape[0], hidden_size=emb.shape[1], head_dim=head_dim,
        intermediate_size=sd[prefix + 'layers.0.mlp.gate_proj.weight'].shape[0],
        num_hidden_layers=_count(sd, prefix + 'layers.'),
        num_attention_heads=sd[prefix + 'layers.0.self_attn.q_proj.weight'].shape[0] // head_dim,
        num_key_value_heads=sd[prefix + 'layers.0.self_attn.k_proj.weight'].shape[0] // head_dim,
        rms_norm_eps=1e-6, attention_bias=False)


def build_text_encoder(kind: str, path, dtype, cancel_token=None):
    sd = _load_state(path, dtype, keep=lambda k: not k.startswith(('lm_head.', 'model.lm_head.')),
                     cancel_token=cancel_token)
    name = Path(path).name
    if kind in ('qwen3_4b', 'qwen3_06b'):
        from transformers import Qwen3Config, Qwen3Model
        sd = {k[len('model.'):] if k.startswith('model.') else k: v for k, v in sd.items()}
        cfg = Qwen3Config(**_language_config(sd), tie_word_embeddings=False,
                          max_position_embeddings=40960 if kind == 'qwen3_4b' else 32768,
                          rope_parameters={'rope_type': 'default', 'rope_theta': 1e6})
        return _build(lambda: Qwen3Model(cfg), sd, name)

    from transformers import Qwen3VLConfig, Qwen3VLModel

    def rename(k):                      # ComfyUI ('model.', 'visual.') and Hugging Face names → transformers' names
        for old, new in (('model.language_model.', 'language_model.'), ('model.visual.', 'visual.'),
                         ('language_model.', 'language_model.'), ('visual.', 'visual.'), ('model.', 'language_model.')):
            if k.startswith(old):
                return new + k[len(old):]
        return 'language_model.' + k

    sd = {rename(k): v for k, v in sd.items()}
    text = _language_config(sd, 'language_model.')
    half = text['head_dim'] // 2
    side = half * 5 // 16               # 24/20/20 for the real 128-wide heads
    text.update(max_position_embeddings=262144, rope_parameters={
        'rope_type': 'default', 'rope_theta': 5e6, 'mrope_section': [half - 2 * side, side, side],
        'mrope_interleaved': True})
    has_vision = 'visual.patch_embed.proj.weight' in sd
    if has_vision:
        width = sd['visual.patch_embed.proj.weight'].shape[0]
        vision = dict(hidden_size=width, intermediate_size=sd['visual.blocks.0.mlp.linear_fc1.weight'].shape[0],
                      depth=_count(sd, 'visual.blocks.'), num_heads=16 if width % 16 == 0 else 2,
                      out_hidden_size=sd['visual.merger.linear_fc2.weight'].shape[0],
                      num_position_embeddings=sd['visual.pos_embed.weight'].shape[0],
                      patch_size=sd['visual.patch_embed.proj.weight'].shape[-1],
                      deepstack_visual_indexes=[5, 11, 17][:_count(sd, 'visual.deepstack_merger_list.')])
    else:                               # text-only export: a tiny unused image tower keeps the class happy
        vision = dict(hidden_size=16, intermediate_size=16, depth=1, num_heads=2, patch_size=4,
                      out_hidden_size=text['hidden_size'], num_position_embeddings=16, deepstack_visual_indexes=[0])
    cfg = Qwen3VLConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)
    if not has_vision:
        stub = Qwen3VLModel(cfg).visual
        for k, v in stub.state_dict().items():
            sd['visual.' + k] = torch.zeros_like(v, dtype=dtype)
        del stub
    return _build(lambda: Qwen3VLModel(cfg), sd, name)


# ───────────────────────────── VAEs ─────────────────────────────
def build_vae(kind: str, path, dtype, cancel_token=None):
    import diffusers
    from diffusers.loaders import single_file_utils as sfu
    sd = _load_state(path, dtype, cancel_token=cancel_token)
    sd = {k[len('first_stage_model.'):] if k.startswith('first_stage_model.') else k: v for k, v in sd.items()}
    name = Path(path).name
    if kind == 'qwen':
        if 'encoder.conv1.weight' in sd:                    # original Wan layout
            sd = sfu.convert_wan_vae_to_diffusers(sd)
        base = sd['encoder.conv_in.weight'].shape[0]
        z = sd['post_quant_conv.weight'].shape[0]
        widths, downs, res, i = [], [], 0, 0
        while i < _count(sd, 'encoder.down_blocks.'):
            p = f'encoder.down_blocks.{i}.'
            if p + 'conv1.weight' in sd:
                if not downs:
                    res += 1
                width = sd[p + 'conv1.weight'].shape[0]
            else:                                           # a resample ends the level
                widths.append(width)
                downs.append(any(k.startswith(p + 'time_conv.') for k in sd))
            i += 1
        widths.append(width)
        cfg = dict(base_dim=base, z_dim=z, dim_mult=[w // base for w in widths], num_res_blocks=res, attn_scales=[],
                   temperal_downsample=downs)
        if z != 16:                                         # the class defaults are the 16-channel Qwen-Image values
            cfg.update(latents_mean=[0.0] * z, latents_std=[1.0] * z)
        return _build(lambda: diffusers.AutoencoderKLQwenImage(**cfg), sd, name)

    ldm = 'encoder.down.0.block.0.conv1.weight' in sd
    level_prefix = 'encoder.down.' if ldm else 'encoder.down_blocks.'
    levels = _count(sd, level_prefix)
    res_key = 'block.' if ldm else 'resnets.'
    widths = [sd[f'{level_prefix}{i}.{res_key}0.conv1.weight'].shape[0] for i in range(levels)]
    latent = sd['decoder.conv_in.weight'].shape[1]
    quant = any(k.startswith(('quant_conv.', 'post_quant_conv.')) for k in sd)
    groups = 32 if widths[0] % 32 == 0 else 4
    cfg = dict(in_channels=3, out_channels=3, latent_channels=latent, block_out_channels=widths,
               down_block_types=['DownEncoderBlock2D'] * levels, up_block_types=['UpDecoderBlock2D'] * levels,
               layers_per_block=_count(sd, f'{level_prefix}0.{res_key}'), norm_num_groups=groups,
               use_quant_conv=quant, use_post_quant_conv=quant,
               scaling_factor=0.3611 if latent == 16 else 1.0, shift_factor=0.1159 if latent == 16 else 0.0)
    if ldm:
        sd = sfu.convert_ldm_vae_checkpoint(sd, cfg)
    return _build(lambda: diffusers.AutoencoderKL(**cfg), sd, name)


# ───────────────────────────── transformers ─────────────────────────────
def _axes(head_dim):
    """Position-embedding split per axis: (32, 48, 48) for the real 128-wide heads."""
    a = head_dim // 4
    b = (head_dim - a) // 2
    b -= b % 2
    return [a, b, head_dim - a - b]


def build_transformer(arch: str, path, dtype, cancel_token=None):
    """Returns (transformer, adapter); adapter is Anima's text conditioner, None for the others."""
    import diffusers
    from diffusers.loaders import single_file_utils as sfu
    header = part_header(path)
    info = dit.detect(list(header))
    name = Path(path).name

    def keep(k):                        # an all-in-one file also carries its text encoder and VAE: leave those out
        return not k.startswith(('text_encoders.', 'vae.', 'first_stage_model.'))

    sd = _load_state(path, dtype, keep=keep, cancel_token=cancel_token)
    sd = {dit.strip_prefix(k)[1]: v for k, v in sd.items()}

    if arch == 'zimage':
        if info.layout == 'original':
            sd = sfu.convert_z_image_transformer_checkpoint_to_diffusers(sd)
        dim = sd['all_x_embedder.2-1.weight'].shape[0]
        head_dim = sd['layers.0.attention.norm_q.weight'].shape[0]
        cfg = dict(dim=dim, in_channels=sd['all_x_embedder.2-1.weight'].shape[1] // 4,
                   n_layers=_count(sd, 'layers.'), n_refiner_layers=_count(sd, 'noise_refiner.'),
                   n_heads=sd['layers.0.attention.to_q.weight'].shape[0] // head_dim,
                   n_kv_heads=sd['layers.0.attention.to_k.weight'].shape[0] // head_dim,
                   cap_feat_dim=sd['cap_embedder.1.weight'].shape[1], axes_dims=_axes(head_dim),
                   axes_lens=[1536, 512, 512])
        return _build(lambda: diffusers.ZImageTransformer2DModel(**cfg), sd, name), None

    if arch == 'krea2':
        if info.layout == 'original':
            sd = sfu.convert_krea2_transformer_checkpoint_to_diffusers(sd)
        head_dim = sd['transformer_blocks.0.attn.norm_q.weight'].shape[0]
        fusion = 'text_fusion.layerwise_blocks.0.'
        text_head = sd[fusion + 'attn.norm_q.weight'].shape[0]

        def mlp(prefix):
            return next(sd[prefix + n].shape[0] for n in ('ff.up.weight', 'ff.gate.weight') if prefix + n in sd)

        cfg = dict(in_channels=sd['img_in.weight'].shape[1], num_layers=_count(sd, 'transformer_blocks.'),
                   attention_head_dim=head_dim,
                   num_attention_heads=sd['transformer_blocks.0.attn.to_q.weight'].shape[0] // head_dim,
                   num_key_value_heads=sd['transformer_blocks.0.attn.to_k.weight'].shape[0] // head_dim,
                   intermediate_size=mlp('transformer_blocks.0.'),
                   timestep_embed_dim=sd['time_embed.linear_1.weight'].shape[1],
                   text_hidden_dim=sd[fusion + 'attn.to_q.weight'].shape[1],
                   num_text_layers=sd['text_fusion.projector.weight'].shape[1],
                   text_num_attention_heads=sd[fusion + 'attn.to_q.weight'].shape[0] // text_head,
                   text_num_key_value_heads=sd[fusion + 'attn.to_k.weight'].shape[0] // text_head,
                   text_intermediate_size=mlp(fusion),
                   num_layerwise_text_blocks=_count(sd, 'text_fusion.layerwise_blocks.'),
                   num_refiner_text_blocks=_count(sd, 'text_fusion.refiner_blocks.'),
                   axes_dims_rope=tuple(_axes(head_dim)))
        return _build(lambda: diffusers.Krea2Transformer2DModel(**cfg), sd, name), None

    # Anima = Cosmos-Predict2 transformer + a small text adapter stored in the same file
    adapter_sd = {}
    for k in list(sd):
        for p in ('llm_adapter.', 'text_conditioner.'):
            if k.startswith(p):
                adapter_sd[k[len(p):]] = sd.pop(k)
    if info.layout == 'original':
        sd = sfu.convert_cosmos_transformer_checkpoint_to_diffusers(sd)
    head_dim = sd['transformer_blocks.0.attn1.norm_q.weight'].shape[0]
    hidden = sd['patch_embed.proj.weight'].shape[0]
    in_ch = sd['patch_embed.proj.weight'].shape[1] // 4 - 1
    text_dim = sd['transformer_blocks.0.attn2.to_k.weight'].shape[1]
    # The extra input channel is the "padding mask", always zero for text-to-image. diffusers would resize it with
    # torchvision (not installed by this app), so it is declared as an ordinary channel and the pipeline adds it.
    cfg = dict(in_channels=in_ch + 1, concat_padding_mask=False, out_channels=sd['proj_out.weight'].shape[0] // 4,
               num_attention_heads=sd['transformer_blocks.0.attn1.to_q.weight'].shape[0] // head_dim,
               attention_head_dim=head_dim, num_layers=_count(sd, 'transformer_blocks.'),
               mlp_ratio=sd['transformer_blocks.0.ff.net.0.proj.weight'].shape[0] / hidden,
               text_embed_dim=text_dim, adaln_lora_dim=sd['transformer_blocks.0.norm1.linear_1.weight'].shape[0],
               max_size=(128, 240, 240), patch_size=(1, 2, 2), rope_scale=(1.0, 4.0, 4.0),
               extra_pos_embed_type=None, encoder_hidden_states_channels=text_dim)
    transformer = _build(lambda: diffusers.CosmosTransformer3DModel(**cfg), sd, name)
    model_dim = adapter_sd['blocks.0.norm_cross_attn.weight'].shape[0]
    acfg = dict(source_dim=adapter_sd['blocks.0.cross_attn.k_proj.weight'].shape[1],
                target_dim=adapter_sd['embed.weight'].shape[1], model_dim=model_dim,
                num_layers=_count(adapter_sd, 'blocks.'),
                num_attention_heads=model_dim // adapter_sd['blocks.0.cross_attn.q_norm.weight'].shape[0],
                target_vocab_size=adapter_sd['embed.weight'].shape[0])
    adapter = _build(lambda: diffusers.AnimaTextConditioner(**acfg), adapter_sd, f'the text adapter in {name}')
    return transformer, adapter


# ───────────────────────────── pipelines ─────────────────────────────
def build_pipeline(arch_key: str, model_path, te_path, vae_path, dtype, log_cb, progress_cb, cancel_token=None):
    """arch_key is the app's preset key ('zimage_turbo', 'krea2_turbo', 'krea2_raw', 'anima')."""
    import diffusers
    arch = arch_key.split('_')[0]
    need = NEEDS[arch]

    def stage(pct, text):
        if cancel_token is not None:
            cancel_token.check()
        progress_cb(pct)
        log_cb(text)

    try:
        stage(10, f'  Model: {Path(model_path).name}')
        transformer, adapter = build_transformer(arch, model_path, dtype, cancel_token)
        stage(45, f'  Text encoder: {Path(te_path).name}')
        text_encoder = build_text_encoder(need['te'], te_path, dtype, cancel_token)
        stage(75, f'  VAE: {Path(vae_path).name}')
        vae = build_vae(need['vae'], vae_path, dtype, cancel_token)
        stage(85, '  Assembling the pipeline (bundled tokenizer, no downloads) ...')
        tokenizer = qwen_tokenizer()
        if arch == 'zimage':
            return diffusers.ZImagePipeline(
                scheduler=diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae, text_encoder=text_encoder,
                tokenizer=tokenizer, transformer=transformer)
        if arch == 'krea2':
            scheduler = diffusers.FlowMatchEulerDiscreteScheduler(
                use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15, base_image_seq_len=256,
                max_image_seq_len=6400, time_shift_type='exponential')
            n = transformer.config.num_text_layers
            return diffusers.Krea2Pipeline(
                scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                transformer=transformer, is_distilled=arch_key == 'krea2_turbo',
                text_encoder_select_layers=tuple(range(2, 2 + 3 * n, 3)))
        from anima_pipeline import AnimaLocalPipeline
        return AnimaLocalPipeline(
            scheduler=diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae, text_encoder=text_encoder,
            tokenizer=tokenizer, t5_tokenizer=t5_tokenizer(), text_conditioner=adapter, transformer=transformer)
    finally:
        gc.collect()
