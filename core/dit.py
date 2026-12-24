"""Transformer (DiT) checkpoints: Krea 2, Z-Image and Anima (added in v2.6).

These models are not UNets, so the SDXL "20 blocks" and LoRA-name rules do not apply. This module holds everything that
is specific to them and is deliberately free of heavy imports (no torch) so it can be tested on its own:

* ``detect(keys)``        which model a checkpoint is, and which key naming it uses ("original" = the single-file / ComfyUI
                          layout, "diffusers" = the diffusers layout), with or without a ``diffusion_model.`` / ``net.`` prefix;
* ``Layout``              maps every tensor to one of the app's 20 block slots (see SLOT_HELP) and to a coarse category;
* ``LoraResolver``        finds which tensor(s) a LoRA module belongs to, for every common LoRA naming style, including Z-Image's
                          fused ``qkv`` (a LoRA written for split to_q/to_k/to_v is applied to the matching rows);
* ``scaled_fp8_problem``  refuses ComfyUI "fp8 scaled" files, whose weights cannot be merged without their scales.

Every name table below comes from the code of the `diffusers` library (``convert_*_transformer_checkpoint_to_diffusers`` and
``_convert_non_diffusers_*_lora_to_diffusers``) and is checked in tests/test_dit.py against the real tiny models and the real
converters of the installed diffusers. See docs/ARCH_NOTES.md.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

LABELS = {'krea2': 'Krea 2', 'zimage': 'Z-Image', 'anima': 'Anima'}

SLOT_HELP = ('Slot 0 = everything on the input side (embedders, text fusion, refiners, the Anima LLM adapter); '
             'slots 1-18 = the main transformer blocks from first to last, in 18 equal groups; slot 19 = the output layer.')
N_GROUPS = 18

# Prefixes a single-file checkpoint may carry in front of the real module name.
PREFIXES = ('model.diffusion_model.', 'diffusion_model.', 'net.')


class ArchInfo(NamedTuple):
    arch: str            # 'krea2' | 'zimage' | 'anima'
    layout: str          # 'original' | 'diffusers'
    prefix: str          # '' or one of PREFIXES (the one all keys share)

    @property
    def label(self) -> str:
        return LABELS[self.arch]


def strip_prefix(k: str) -> Tuple[str, str]:
    for p in PREFIXES:
        if k.startswith(p):
            return p, k[len(p):]
    return '', k


def read_header(path) -> dict:
    """The safetensors header only (a few KB, never the weights)."""
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        if n > 100 * 1024 * 1024:
            raise ValueError('not a safetensors file')
        return json.loads(f.read(n).decode('utf-8'))


# ───────────────────────────── detection ─────────────────────────────
def detect(keys) -> Optional[ArchInfo]:
    """Which transformer model do these tensor names belong to? None = not one of the three (SDXL, SD1.5, unknown)."""
    keys = [k for k in keys if k != '__metadata__']
    if not keys:
        return None
    if any('model.diffusion_model.input_blocks.' in k for k in keys) or any(k.startswith(('conditioner.', 'cond_stage_model.')) for k in keys):
        return None
    pfx = ''
    for p in PREFIXES:
        if sum(k.startswith(p) for k in keys) >= max(1, len(keys) // 2):
            pfx = p
            break
    core = [k[len(pfx):] if pfx and k.startswith(pfx) else k for k in keys]
    cs = set(core)
    # Krea 2: text fusion stack (the only model with it)
    if 'txtfusion.projector.weight' in cs or any(k.startswith('txtfusion.') for k in core):
        return ArchInfo('krea2', 'original', pfx)
    if 'text_fusion.projector.weight' in cs or any(k.startswith('text_fusion.') for k in core):
        return ArchInfo('krea2', 'diffusers', pfx)
    # Z-Image: learned padding tokens + noise/context refiners + a 'layers' stack
    if any(k in cs for k in ('x_pad_token', 'cap_pad_token')) and any(k.startswith('layers.') for k in core):
        orig = any('.attention.qkv.' in k for k in core) or any(k.startswith(('x_embedder.', 'final_layer.')) for k in core)
        return ArchInfo('zimage', 'original' if orig else 'diffusers', pfx)
    # Anima (Cosmos-Predict2 family + 'llm_adapter')
    if any(k.startswith('llm_adapter.') for k in core) or any('adaln_modulation_self_attn' in k for k in core):
        return ArchInfo('anima', 'original', pfx)
    if any(k.startswith('text_conditioner.') for k in core) or \
            any(re.match(r'transformer_blocks\.\d+\.attn2\.', k) for k in core) and any(k.startswith('norm_out.') for k in core):
        return ArchInfo('anima', 'diffusers', pfx)
    return None


def detect_file(path) -> Optional[ArchInfo]:
    try:
        return detect(list(read_header(path).keys()))
    except Exception:
        return None


# ───────────────────────────── block slots ─────────────────────────────
_MAIN = {('krea2', 'original'): r'^blocks\.(\d+)\.', ('krea2', 'diffusers'): r'^transformer_blocks\.(\d+)\.',
         ('zimage', 'original'): r'^layers\.(\d+)\.', ('zimage', 'diffusers'): r'^layers\.(\d+)\.',
         ('anima', 'original'): r'^blocks\.(\d+)\.', ('anima', 'diffusers'): r'^transformer_blocks\.(\d+)\.'}
_FINAL = {'krea2': ('last.', 'final_layer.'), 'zimage': ('final_layer.', 'all_final_layer.', 'norm_final.'),
          'anima': ('final_layer.', 'norm_out.', 'proj_out.')}


class Layout:
    """Where every tensor of one checkpoint sits: slot 0-19 (see SLOT_HELP) and a coarse category for the merge report."""

    def __init__(self, keys):
        self.info = detect(keys)
        if self.info is None:
            raise ValueError('not a Krea 2 / Z-Image / Anima checkpoint')
        self._re = re.compile(_MAIN[(self.info.arch, self.info.layout)])
        top = -1
        for k in keys:
            m = self._re.match(strip_prefix(k)[1]) if k != '__metadata__' else None
            if m:
                top = max(top, int(m.group(1)))
        self.n_main = top + 1
        self._cache: Dict[str, int] = {}

    def slot(self, k: str) -> int:
        s = self._cache.get(k)
        if s is None:
            core = strip_prefix(k)[1]
            m = self._re.match(core)
            if m and self.n_main:
                s = 1 + (int(m.group(1)) * N_GROUPS) // self.n_main
            elif core.startswith(_FINAL[self.info.arch]):
                s = 19
            else:
                s = 0
            self._cache[k] = s
        return s

    def category(self, k: str) -> str:
        s = self.slot(k)
        if s == 0:
            return 'input'
        if s == 19:
            return 'output'
        return 'input' if s <= 6 else ('mid' if s <= 12 else 'output')


# ───────────────────────────── scaled fp8 ─────────────────────────────
def scaled_fp8_problem(header: dict) -> Optional[str]:
    """ComfyUI ships "fp8 scaled" files: fp8 weights plus a separate scale per weight. Blending the raw fp8 numbers ignores
    the scales and silently produces garbage, so these files are refused. Returns the reason or None."""
    for k, v in header.items():
        if k == '__metadata__':
            continue
        if str(v.get('dtype', '')).startswith('F8'):
            return (f'this file stores its weights in 8-bit (fp8) form ({k}). Blending fp8 numbers directly gives wrong results. '
                    'Use the bf16 / fp16 version of the model instead.')
        if k.endswith(('.scale_weight', '.weight_scale', '.comfy_quant', '.scale_input', '.input_scale')):
            return (f'this file carries quantisation scales ({k}), so it is a quantised ("scaled") checkpoint. '
                    'Use the bf16 / fp16 version of the model instead.')
    return None


# ───────────────────────────── name tables (from diffusers) ─────────────────────────────
# (original, diffusers) pairs applied to dotted module paths. Each pattern is anchored so that applying a table twice, or to a
# name that is already in the other layout, changes nothing.
_B = r'(?<![\w])'      # not in the middle of a word

_KREA2 = [
    (r'^first\b', 'img_in'), (r'^last\.linear\b', 'final_layer.linear'),
    (r'^tmlp\.0\b', 'time_embed.linear_1'), (r'^tmlp\.2\b', 'time_embed.linear_2'), (r'^tproj\.1\b', 'time_mod_proj'),
    (r'^txtmlp\.1\b', 'txt_in.linear_1'), (r'^txtmlp\.3\b', 'txt_in.linear_2'),
    (r'^txtfusion\.', 'text_fusion.'), (r'^blocks\.', 'transformer_blocks.'),
    (r'\.attn\.wq\b', '.attn.to_q'), (r'\.attn\.wk\b', '.attn.to_k'), (r'\.attn\.wv\b', '.attn.to_v'),
    (r'\.attn\.wo\b', '.attn.to_out.0'), (r'\.attn\.gate\b', '.attn.to_gate'),
    (r'\.mlp\.(gate|up|down)\b', r'.ff.\1'),
]
_ANIMA = [
    (r'^blocks\.', 'transformer_blocks.'),
    (r'adaln_modulation_self_attn\.1', 'norm1.linear_1'), (r'adaln_modulation_self_attn\.2', 'norm1.linear_2'),
    (r'adaln_modulation_cross_attn\.1', 'norm2.linear_1'), (r'adaln_modulation_cross_attn\.2', 'norm2.linear_2'),
    (r'adaln_modulation_mlp\.1', 'norm3.linear_1'), (r'adaln_modulation_mlp\.2', 'norm3.linear_2'),
    (r'\bself_attn\.q_proj', 'attn1.to_q'), (r'\bself_attn\.k_proj', 'attn1.to_k'), (r'\bself_attn\.v_proj', 'attn1.to_v'),
    (r'\bself_attn\.output_proj', 'attn1.to_out.0'),
    (r'\bcross_attn\.q_proj', 'attn2.to_q'), (r'\bcross_attn\.k_proj', 'attn2.to_k'), (r'\bcross_attn\.v_proj', 'attn2.to_v'),
    (r'\bcross_attn\.output_proj', 'attn2.to_out.0'),
    (r'\bmlp\.layer1\b', 'ff.net.0.proj'), (r'\bmlp\.layer2\b', 'ff.net.2'),
    (r'^final_layer\.adaln_modulation\.1', 'norm_out.linear_1'), (r'^final_layer\.adaln_modulation\.2', 'norm_out.linear_2'),
    (r'^final_layer\.linear\b', 'proj_out'),
    (r'^llm_adapter\.', 'text_conditioner.'),
]
_ZIMAGE = [
    (r'\.attention\.out\b', '.attention.to_out.0'),
]


def to_diffusers_name(arch: str, name: str) -> str:
    """Original -> diffusers module/tensor name (no prefix). Names already in diffusers form come back unchanged."""
    table = {'krea2': _KREA2, 'anima': _ANIMA, 'zimage': _ZIMAGE}[arch]
    for pat, rep in table:
        name = re.sub(pat, rep, name)
    return name


def _invert_simple(arch: str, name: str) -> str:
    """Diffusers -> original, for the 1:1 renames (everything except Z-Image's fused qkv)."""
    pairs = {'krea2': [(d, o) for o, d in [
        ('first', 'img_in'), ('last.linear', 'final_layer.linear'), ('tmlp.0', 'time_embed.linear_1'), ('tmlp.2', 'time_embed.linear_2'),
        ('tproj.1', 'time_mod_proj'), ('txtmlp.1', 'txt_in.linear_1'), ('txtmlp.3', 'txt_in.linear_2')]]}
    out = name
    if arch == 'krea2':
        for d, o in pairs['krea2']:
            if out == d or out.startswith(d + '.'):
                out = o + out[len(d):]
        out = re.sub(r'^text_fusion\.', 'txtfusion.', out)
        out = re.sub(r'^transformer_blocks\.', 'blocks.', out)
        for o, d in (('wq', 'to_q'), ('wk', 'to_k'), ('wv', 'to_v'), ('wo', 'to_out.0'), ('gate', 'to_gate')):
            out = re.sub(r'\.attn\.' + re.escape(d) + r'\b', '.attn.' + o, out)
        out = re.sub(r'\.ff\.(gate|up|down)\b', r'.mlp.\1', out)
    elif arch == 'anima':
        out = re.sub(r'^transformer_blocks\.', 'blocks.', out)
        for o, d in (('adaln_modulation_self_attn.1', 'norm1.linear_1'), ('adaln_modulation_self_attn.2', 'norm1.linear_2'),
                     ('adaln_modulation_cross_attn.1', 'norm2.linear_1'), ('adaln_modulation_cross_attn.2', 'norm2.linear_2'),
                     ('adaln_modulation_mlp.1', 'norm3.linear_1'), ('adaln_modulation_mlp.2', 'norm3.linear_2'),
                     ('self_attn.q_proj', 'attn1.to_q'), ('self_attn.k_proj', 'attn1.to_k'), ('self_attn.v_proj', 'attn1.to_v'),
                     ('self_attn.output_proj', 'attn1.to_out.0'), ('cross_attn.q_proj', 'attn2.to_q'),
                     ('cross_attn.k_proj', 'attn2.to_k'), ('cross_attn.v_proj', 'attn2.to_v'),
                     ('cross_attn.output_proj', 'attn2.to_out.0'), ('mlp.layer1', 'ff.net.0.proj'), ('mlp.layer2', 'ff.net.2')):
            out = out.replace(d, o)
        out = re.sub(r'^norm_out\.linear_1', 'final_layer.adaln_modulation.1', out)
        out = re.sub(r'^norm_out\.linear_2', 'final_layer.adaln_modulation.2', out)
        out = re.sub(r'^proj_out\b', 'final_layer.linear', out)
        out = re.sub(r'^text_conditioner\.', 'llm_adapter.', out)
    elif arch == 'zimage':
        out = re.sub(r'\.attention\.to_out\.0\b', '.attention.out', out)
    return out


def module_aliases(arch: str, layout: str, module: str) -> List[str]:
    """Every name a LoRA may use for this checkpoint module (dotted, no prefix, no '.weight')."""
    names = {module}
    names.add(to_diffusers_name(arch, module))
    names.add(_invert_simple(arch, module))
    out = set(names)
    for n in names:
        if arch == 'zimage':
            n2 = re.sub(r'\.attention\.to_out\.0\b', '.attention.to_out', n)
            out.add(n2)
    return sorted(out)


# ───────────────────────────── LoRA targets ─────────────────────────────
class Target(NamedTuple):
    key: str                       # checkpoint tensor to change (full key, with prefix)
    src: Optional[slice]           # rows of the LoRA's delta to use (None = all)
    dst: Optional[slice]           # rows of the tensor to change (None = all)


class Plan(NamedTuple):
    delta_shape: tuple             # shape the LoRA module's full delta must have
    targets: List[Target]


# LoRA module-name prefixes (checked longest first). 'lora_unet_' etc. flatten the rest with underscores.
_LORA_PREFIXES = ('base_model.model.', 'diffusion_model.', 'lora_transformer_', 'lora_unet_', 'transformer.', 'net.',
                  'model.diffusion_model.')


def _flat(s: str) -> str:
    return re.sub(r'[._]+', '_', s).lower()


class LoraResolver:
    """module name used inside a LoRA file -> Plan (which tensors of this checkpoint change, and how)."""

    def __init__(self, keys, shapes: Dict[str, tuple]):
        self.info = detect(keys)
        if self.info is None:
            raise ValueError('not a Krea 2 / Z-Image / Anima checkpoint')
        arch, layout = self.info.arch, self.info.layout
        self._table: Dict[str, Plan] = {}
        mods = {}
        for k in keys:
            if k == '__metadata__' or not k.endswith('.weight'):
                continue
            core = strip_prefix(k)[1][:-len('.weight')]
            shp = tuple(shapes.get(k, ()))
            if len(shp) >= 2:
                mods[core] = (k, shp)
        for core, (k, shp) in mods.items():
            plans = [(core, Plan(shp, [Target(k, None, None)]))]
            if arch == 'zimage' and layout == 'original' and core.endswith('.attention.qkv'):
                base = core[:-len('qkv')]
                d = shp[0] // 3
                for i, p in enumerate(('to_q', 'to_k', 'to_v')):
                    plans.append((base + p, Plan((d,) + shp[1:], [Target(k, None, slice(i * d, (i + 1) * d))])))
            for name, plan in plans:
                for al in module_aliases(arch, layout, name):
                    self._table.setdefault(_flat(al), plan)
        if arch == 'zimage' and layout == 'diffusers':
            # a LoRA written for the original fused qkv, applied to a checkpoint with split to_q / to_k / to_v
            for core in list(mods):
                if core.endswith('.attention.to_q'):
                    base = core[:-len('to_q')]
                    parts = [base + 'to_q', base + 'to_k', base + 'to_v']
                    if all(p in mods for p in parts):
                        rows = [mods[p][1][0] for p in parts]
                        tg = []
                        o = 0
                        for p, r in zip(parts, rows):
                            tg.append(Target(mods[p][0], slice(o, o + r), None))
                            o += r
                        shp = (o,) + mods[core][1][1:]
                        self._table.setdefault(_flat(base + 'qkv'), Plan(shp, tg))

    def resolve(self, module_base: str) -> Optional[Plan]:
        name = module_base
        for p in sorted(_LORA_PREFIXES, key=len, reverse=True):
            if name.startswith(p):
                name = name[len(p):]
                break
        name = re.sub(r'^default\.', '', name).replace('.default.', '.')
        return self._table.get(_flat(name))

    def aliases(self) -> int:
        return len(self._table)
