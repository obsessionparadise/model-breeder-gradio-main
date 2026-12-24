"""
Model Breeder — doctor
=======================
Checks that this machine can actually run the app, and says exactly what to fix when it can't.

    webui.bat --doctor          (Windows)        python doctor.py          (anywhere, inside the venv)

What it checks (each line is PASS / WARN / FAIL, with a fix for anything that isn't PASS):
  * Python / OS, and the versions of every library the app relies on
  * GPU: is an NVIDIA GPU present, and can PyTorch actually use it (the classic Windows "CPU build" trap)
  * Disk space, OneDrive, Windows long-path support, Hugging Face login and reachability
  * The merge/bake engine, end to end, on tiny synthetic checkpoints
  * Image generation, end to end, using a REAL diffusers pipeline built from random tiny weights
    (offline, ~10 s) driven through the app's own generation code — so a diffusers/transformers
    version incompatibility shows up here, in plain words, instead of in the middle of a generation.

The full report is also saved to  model_breeder_data/logs/doctor_report.txt  so you can send it to someone.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

CORE = Path(__file__).resolve().parent
ROOT = CORE.parent
sys.path.insert(0, str(CORE))

_lines: list = []
_counts = {'PASS': 0, 'WARN': 0, 'FAIL': 0}


def out(status: str, what: str, fix: str = '') -> None:
    _counts[status] = _counts.get(status, 0) + 1
    line = f'[{status:4s}] {what}'
    if fix:
        line += f'\n         -> {fix}'
    _lines.append(line)
    print(line, flush=True)


def head(title: str) -> None:
    text = f'\n== {title} ' + '=' * max(3, 60 - len(title))
    _lines.append(text)
    print(text, flush=True)


def version_of(pkg: str):
    try:
        from importlib import metadata
        return metadata.version(pkg)
    except Exception:
        return None


def _ver_tuple(v: str):
    parts = []
    for p in v.replace('+', '.').split('.')[:3]:
        digits = ''.join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


# ─────────────────────────────────────────────────────────────────────────
def check_system():
    head('System')
    out('PASS' if sys.version_info >= (3, 11) else 'FAIL',
        f'Python {platform.python_version()} ({platform.architecture()[0]}) on {platform.platform()}',
        '' if sys.version_info >= (3, 11) else 'Install 64-bit Python 3.12 and recreate the venv (delete the venv folder).')
    if sys.maxsize <= 2 ** 32:
        out('FAIL', '32-bit Python', 'PyTorch needs 64-bit Python.')
    try:
        from guards import total_ram_bytes, available_ram_bytes
        t, a = total_ram_bytes(), available_ram_bytes()
        if t:
            out('PASS' if t >= 8e9 else 'WARN', f'RAM: {t / 1e9:.1f} GB total, {a / 1e9:.1f} GB free',
                '' if t >= 8e9 else 'Under 8 GB RAM: merging works (it streams), but loading big models will be tight.')
    except Exception as e:
        out('WARN', f'could not read RAM ({e})')


def check_packages():
    head('Libraries')
    need = ['torch', 'numpy', 'safetensors', 'gradio', 'Pillow', 'psutil', 'huggingface_hub',
            'diffusers', 'transformers', 'accelerate', 'omegaconf', 'torchsde']
    for pkg in need:
        v = version_of(pkg)
        if v is None:
            out('FAIL', f'{pkg}: NOT INSTALLED', 'Run webui.bat --reinstall')
        else:
            out('PASS', f'{pkg} {v}')
    g = version_of('gradio')
    if g and not ((6, 32) <= _ver_tuple(g) < (6, 40)):
        out('WARN', f'gradio {g} is outside the tested range (6.32 - 6.39)',
            'The app should still work, but the styling is only verified on the tested range. '
            'To return to it:  pip install "gradio>=6.32,<6.40"')


def check_gpu():
    head('GPU')
    smi = shutil.which('nvidia-smi')
    for cand in (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
        smi = smi or (cand if Path(cand).exists() else None)
    gpu_name = driver = None
    if smi:
        try:
            r = subprocess.run([smi, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                gpu_name, driver, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
                out('PASS', f'NVIDIA GPU: {gpu_name}, driver {driver}, {mem}')
        except Exception as e:
            out('WARN', f'nvidia-smi failed ({e})')
    else:
        out('WARN', 'No NVIDIA GPU / driver found (nvidia-smi missing)',
            'Fine for merging and baking. Image generation will run on the CPU and be slow.')
    try:
        import torch
        cuda = torch.cuda.is_available()
        build = torch.version.cuda
        out('PASS' if (cuda or not gpu_name) else 'FAIL',
            f'PyTorch {torch.__version__}: CUDA available = {cuda}' + (f' (built for CUDA {build})' if build else ' (CPU-only build)'),
            '' if (cuda or not gpu_name) else
            ('You have an NVIDIA GPU but PyTorch cannot use it. ' +
             ('This is the CPU-only build: run  webui.bat --reinstall  (it installs the CUDA build). ' if not build else
              'The driver is probably too old for this CUDA version: update the NVIDIA driver, or set '
              'TORCH_INDEX_URL to https://download.pytorch.org/whl/cu126 in webui-user.bat and run --reinstall.')))
        if cuda:
            free, total = torch.cuda.mem_get_info()
            out('PASS' if total >= 6e9 else 'WARN', f'VRAM: {free / 1e9:.1f} / {total / 1e9:.1f} GB free',
                '' if total >= 6e9 else 'Under 6 GB VRAM: SD1.5 is fine; larger models will use slower CPU offload.')
            out('PASS', f'bfloat16 supported: {torch.cuda.is_bf16_supported()}')
    except Exception as e:
        out('FAIL', f'PyTorch could not be imported: {e}', 'Run webui.bat --reinstall')


def check_environment():
    head('Disk, paths and network')
    try:
        import setup_workspace
        ws = setup_workspace.setup_workspace(verbose=False) if hasattr(setup_workspace, 'setup_workspace') else None
        data_dir = Path(getattr(ws, 'data_dir', ROOT / 'model_breeder_data'))
    except Exception:
        data_dir = ROOT / 'model_breeder_data'
    free = shutil.disk_usage(str(data_dir)).free / 1e9
    out('PASS' if free >= 20 else 'WARN', f'Workspace {data_dir}: {free:.0f} GB free',
        '' if free >= 20 else 'Models are 2-25 GB each; set MODEL_BREEDER_DIR (webui-user.bat) to a bigger drive.')
    if 'onedrive' in str(data_dir).lower():
        out('WARN', 'Workspace is inside OneDrive', 'Sync of multi-GB files is slow and can lock files. Move it (MODEL_BREEDER_DIR).')
    try:
        import guards
        hf = guards.resolve_hf_cache_dir()
        out('PASS', f'Hugging Face cache: {hf} ({shutil.disk_usage(str(hf if hf.exists() else hf.parent if hf.parent.exists() else data_dir)).free / 1e9:.0f} GB free)')
        risk = guards.windows_long_path_risk(hf)
        if risk:
            out('WARN', risk[0], risk[1])
        elif os.name == 'nt':
            out('PASS', 'Windows long paths are enabled, or the cache path is short enough')
    except Exception as e:
        out('WARN', f'could not inspect the Hugging Face cache ({e})')
    out('PASS' if os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN') else 'WARN',
        'Hugging Face token ' + ('set' if (os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')) else 'not set'),
        '' if os.environ.get('HF_TOKEN') else 'Only needed for gated models such as Krea 2 (set HF_TOKEN in webui-user.bat).')
    try:
        import urllib.request
        t0 = time.time()
        urllib.request.urlopen(urllib.request.Request('https://huggingface.co', method='HEAD'), timeout=8)
        out('PASS', f'huggingface.co reachable ({(time.time() - t0) * 1000:.0f} ms)')
    except Exception as e:
        out('WARN', f'huggingface.co not reachable ({type(e).__name__})',
            'Needed once to download repo-based models and the SD1.5/SDXL reference config; merging works offline.')


def check_engine():
    head('Merge / bake engine (synthetic checkpoints)')
    try:
        import torch
        from safetensors.torch import save_file
        from safetensors import safe_open
        import engine
        noop = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for i, n in enumerate('ab'):
                save_file({'model.diffusion_model.middle_block.1.weight': torch.full((4, 4), float(i)),
                           'cond_stage_model.transformer.text_model.embeddings.w': torch.ones(4, 4)}, str(td / f'{n}.safetensors'))
            engine.merge_checkpoints(td / 'a.safetensors', td / 'b.safetensors', None, 0.25, 0, td / 'm.safetensors',
                                     True, None, [1.0] * 20, noop, noop)
            with safe_open(str(td / 'm.safetensors'), 'pt') as f:
                v = float(f.get_tensor('model.diffusion_model.middle_block.1.weight')[0, 0])
            out('PASS' if abs(v - 0.25) < 1e-3 else 'FAIL', f'weighted-sum merge produced {v:.3f} (expected 0.250)')
    except Exception as e:
        out('FAIL', f'engine self-test failed: {type(e).__name__}: {e}', 'Run webui.bat --reinstall; if it persists, send doctor_report.txt.')
        _lines.append(traceback.format_exc())


def _tiny_pipeline(td: Path):
    """A real diffusers StableDiffusionPipeline with tiny random weights and a locally-built tokenizer."""
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(8, 16), norm_num_groups=4,
                                down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
                                up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'),
                                cross_attention_dim=8, attention_head_dim=2)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 8), norm_num_groups=4,
                        down_block_types=('DownEncoderBlock2D',) * 2, up_block_types=('UpDecoderBlock2D',) * 2, sample_size=16)
    letters = 'abcdefghijklmnopqrstuvwxyz'
    vocab = {'<|startoftext|>': 0, '<|endoftext|>': 1}
    for ch in letters:
        vocab[ch] = len(vocab)
    for ch in letters:
        vocab[ch + '</w>'] = len(vocab)
    (td / 'vocab.json').write_text(json.dumps(vocab), encoding='utf-8')
    (td / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
    tok = CLIPTokenizer(str(td / 'vocab.json'), str(td / 'merges.txt'), model_max_length=77)
    te = CLIPTextModel(CLIPTextConfig(vocab_size=len(vocab), hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                                      num_attention_heads=2, max_position_embeddings=77, projection_dim=8,
                                      bos_token_id=0, eos_token_id=1, pad_token_id=1))
    return StableDiffusionPipeline(unet=unet, vae=vae, text_encoder=te, tokenizer=tok,
                                   scheduler=DDIMScheduler(), safety_checker=None, feature_extractor=None,
                                   requires_safety_checker=False)


def check_generation():
    head('Image generation (real diffusers pipeline, tiny random weights, offline)')
    try:
        import torch
        import engine
        with tempfile.TemporaryDirectory() as td:
            pipe = _tiny_pipeline(Path(td))
            out('PASS', f'built a real {type(pipe).__name__} with diffusers {version_of("diffusers")} / transformers {version_of("transformers")}')
            sess = engine.ImageGenSession()
            sess.pipe, sess.kind, sess.arch, sess.device = pipe, 'legacy_single_file', 'sd15', 'cpu'
            sess.dtype = torch.float32
            logs, previews, images = [], [], []
            t0 = time.time()
            for kind, img, idx, seed in sess.generate_stream(
                    'a b c', 'd', 3, 5.0, 64, 64, 7, 1, 1, 'Euler a', lambda p: None, logs.append,
                    preview_cb=lambda im, i: previews.append(im)):
                images.append(img)
            ok = len(images) == 1 and images[0].size == (64, 64)
            out('PASS' if ok else 'FAIL', f'generated {len(images)} image(s) {images[0].size if images else ""} in {time.time() - t0:.1f}s '
                f'through the app\'s generation code (scheduler switch, step callbacks, clip-skip)',
                '' if ok else 'Unexpected result; send doctor_report.txt.')
            out('PASS' if previews else 'WARN', f'live preview callback fired {len(previews)} time(s)',
                '' if previews else 'Live preview is unavailable with this diffusers version (generation still works).')
            sess.unload()
    except ImportError as e:
        out('FAIL', f'diffusers/transformers could not be imported: {e}',
            'Run webui.bat --reinstall. If it persists, try:  pip install -U diffusers transformers accelerate  '
            '(or pip install "transformers<5" if the error mentions transformers).')
    except Exception as e:
        out('FAIL', f'generation self-test failed: {type(e).__name__}: {e}',
            'This is a version incompatibility between diffusers/transformers/torch. Send doctor_report.txt. '
            'Merging and baking are not affected.')
        _lines.append(traceback.format_exc())
        print(traceback.format_exc())


def main() -> int:
    print('Model Breeder doctor — checking this machine...\n')
    for step in (check_system, check_packages, check_gpu, check_environment, check_engine, check_generation):
        try:
            step()
        except Exception as e:                      # a broken check must never hide the others
            out('WARN', f'{step.__name__} crashed: {e}')
    summary = (f'\nSummary: {_counts["PASS"]} passed, {_counts["WARN"]} warning(s), {_counts["FAIL"]} failure(s)')
    _lines.append(summary)
    print(summary)
    try:
        d = Path(os.environ.get('MODEL_BREEDER_DIR') or ROOT / 'model_breeder_data') / 'logs'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'doctor_report.txt').write_text('\n'.join(_lines) + '\n', encoding='utf-8')
        print(f'Report saved to {d / "doctor_report.txt"}')
    except OSError:
        pass
    return 1 if _counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
