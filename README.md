# 🧬 Model Breeder — Gradio Edition

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-6d5efc"></a>
  <img alt="python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
  <img alt="status: beta" src="https://img.shields.io/badge/status-beta-f5a524">
  <img alt="visitors" src="https://api.visitorbadge.io/api/visitors?path=YOUR_USERNAME%2Fmodel-breeder&label=visitors&countColor=%236d5efc&style=flat">
</p>

<p align="center">
  <a href="../../archive/refs/heads/main.zip"><img alt="Download ZIP" src="https://img.shields.io/badge/%E2%AC%87%20Download%20ZIP-latest%20version-6d5efc?style=for-the-badge"></a>
  <a href="../../releases/latest"><img alt="Releases" src="https://img.shields.io/badge/Releases-v2.0%20beta-f5a524?style=for-the-badge"></a>
</p>

Merge Stable Diffusion checkpoints, bake LoRAs and VAEs, inspect recipe metadata and
generate images — from a local web UI. Streaming, NaN-safe, OOM-guarded and cancellable.
Works with SD1.5, SDXL, Z-Image Turbo, Krea 2 and (experimentally) Anima. Runs on
**Windows (primary target)**, Linux/macOS and Google Colab.

## Screenshots

> Dark theme shown (the app follows your system setting; a light theme and several accent colours are built in).

### Merge — checkpoints
![Merge checkpoints](docs/screenshots/01-merge-checkpoints.png)
Pick Model A and B, choose one of eight merge methods and the strength. Controls that don't apply to the chosen method are hidden. The right column keeps the Merge button, activity log and health report in view.

### Merge — bake LoRAs
![Bake LoRAs](docs/screenshots/02-merge-lora.png)
Bake up to four LoRAs into a base checkpoint, each with its own weight (negative weights subtract a style). The number box and slider stay in sync and the box can never be left empty or out of range.

### Generate
![Generate](docs/screenshots/03-generate.png)
Load a checkpoint or a Hugging Face repo, write a prompt and preview images as they form. Speed and low-VRAM modes help smaller GPUs.

### Quantize
![Quantize](docs/screenshots/04-quantize.png)
Shrink large models to BF16, FP8, NVFP4, INT4 or INT8, with notes for each mode, an error report and one-click restore.

### Library
![Library](docs/screenshots/05-library.png)
Drag in files and they are sorted automatically. Everything in your workspace is listed with sizes, and you can inspect a file's recipe or delete files after a confirmation.

### Settings
![Settings](docs/screenshots/06-settings.png)
Theme, accent colour, corner style, text size, language, which header items show, animations, and the optional app lock (passcode, password or numpad pattern).

### About
![About](docs/screenshots/07-about.png)
The round **?** button in the header opens this card with the version, features, tips and your system details.

### Languages and light theme
![Japanese interface](docs/screenshots/08-japanese.png)
Eleven interface languages; switching is instant and can be undone.

![Light theme](docs/screenshots/09-light-theme.png)

## The interface

Five tabs (Merge, Generate, Quantize, Library, Settings), one accent colour, a real dark mode (it follows your system setting), and a layout where
**settings sit on the left and the thing you press — Run button, live progress, log — stays in view on
the right.**

| Tab | What it does |
|---|---|
| **Merge** | A switch picks the job: **Checkpoints** (8 methods, per-block weights with a live bar chart, optional VAE bake) · **LoRA** (bake up to 4 LoRA / LoKr / LoHA, optional final blend) · **VAE** (bake a standalone VAE) |
| **Generate** | Load SD1.5/SDXL checkpoints or Z-Image / Krea 2 / Anima from a HF repo or folder; live preview appears as the last gallery tile; every image is saved and captioned with its seed |
| **Quantize** | BF16, FP8 (E4M3/E5M2, plain or scaled), NVFP4, INT4 and INT8 conversion with per-mode notes, error report and one-click restore to FP16 |
| **Settings** | Theme, accent, language (11), header items, animations and the optional app lock |
| **Library** | Drag-and-drop uploads (no size limit, auto-sorted, never overwrites), everything in your workspace at a glance, and a read-only recipe inspector |

Things that make it feel simple: controls that don't apply to the chosen merge method (Model C, β, seed,
ratios) are hidden; a header shows live **RAM / GPU / job status** and a **Stop** button that works for
any running job; progress is a single animated bar with a plain-English caption; finished files
appear in every dropdown automatically; blank output names get a descriptive, collision-free name.

> Scope note: the block-weight presets are generic and content-neutral. You can always type
> any 20-value block-weight vector directly for full manual control.

---

## Quick start (Windows)

1. Install **64-bit Python 3.12** (3.11 also works) from <https://www.python.org/downloads/> and tick
   **"Add python.exe to PATH"**. Python 3.10 is **not** supported (the current `diffusers` needs 3.11+);
   brand-new Python versions may lack PyTorch wheels.
2. **Extract the whole zip** (right-click, *Extract All*) to a short path **outside OneDrive**, e.g. `C:\ModelBreeder`.
   Do not run `webui.bat` from inside the zip window.
3. Double-click **`webui.bat`**. If Windows says *"Windows protected your PC"*, click *More info*, then *Run anyway*.

The first run creates a `venv`, installs everything (several GB — on an NVIDIA machine it
automatically installs the **CUDA build of PyTorch**; plain `pip install torch` on Windows would
give a CPU-only build) and opens the UI at `http://127.0.0.1:7860`. Later runs start in seconds.

Everything you might want to change lives in **`webui-user.bat`** (never edit `webui.bat`):

| Setting | Purpose |
|---|---|
| `COMMANDLINE_ARGS` | flags for the app, see below (default `--inbrowser`) |
| `TORCH_INDEX_URL` | PyTorch wheel index; default `…/whl/cu128`. Older NVIDIA driver? try `cu126`/`cu124`, then `webui.bat --reinstall`. `cpu` = never install CUDA torch |
| `MODEL_BREEDER_DIR` | keep models on another drive, e.g. `D:\ModelBreeder` |
| `HF_HOME`, `HF_TOKEN` | where Hugging Face downloads go; login token for gated models (Krea 2) |
| `PYTHON`, `USE_VENV`, `VENV_DIR` | choose the interpreter / skip the venv |

Launcher flags: `webui.bat --reinstall` (force dependency reinstall), `--skip-venv`, `--test` (run the self-tests),
**`--doctor`** (checks this machine and tells you exactly what to fix — see below).

App flags (put in `COMMANDLINE_ARGS`):

| Flag | Effect |
|---|---|
| `--inbrowser` | open the browser when ready |
| `--port N` | fixed port (default: first free port from 7860, so a stale instance never blocks you) |
| `--listen` | allow other devices on your network (**default is this PC only**) |
| `--share` | public `gradio.live` link |
| `--auth user:password` | require a login — **use this with `--listen` or `--share`** |
| `--allow-unsafe-ckpt` | allow legacy `.ckpt` pickles that fail safe loading (see Security) |

**Linux / macOS:** `./webui.sh`, or by hand: `pip install -r requirements.txt && python app.py`.
(`launcher.py` is cross-platform; `webui.sh` is the shell launcher. It honours quotes in `COMMANDLINE_ARGS`, explains a broken
`venv`, and supports `./webui.sh --doctor` and `./webui.sh --test` like `webui.bat`.)

## Generating with Z-Image Turbo / Krea 2 / Anima

These three ship as a **separate transformer + text-encoder + VAE**, not one
fused checkpoint file — the same modular layout ComfyUI uses
(`diffusion_models/` + `text_encoders/` + `vae/`). In the Image Generator
tab, pick one from the **Architecture** dropdown and the UI switches from
the single-file checkpoint picker to a **HF repo id or local diffusers-
folder path** field, pre-filled with the correct default repo:

| Architecture | Default repo | Recommended steps / CFG | Text encoder | VAE |
|---|---|---|---|---|
| Z-Image Turbo | `Tongyi-MAI/Z-Image-Turbo` | 9 / 0.0 | Qwen3-4B | Flux-derived, 16ch |
| Krea 2 Turbo | `krea/Krea-2-Turbo` (gated — accept the license on the repo page first) | 8 / 0.0 | Qwen3-VL-4B-Instruct | Qwen-Image VAE, 16ch |
| Krea 2 Raw | `krea/Krea-2-Raw` (gated) | 52 / 3.5 | Qwen3-VL-4B-Instruct | Qwen-Image VAE, 16ch |
| Anima Base v1 (experimental) | _left blank — see below_ | ~40 / ~5.0 (community-reported) | Qwen3-0.6B-**Base** (not instruct) | Qwen-Image VAE, 16ch |

Switching architecture automatically resets the Steps/CFG sliders to the
values above. Krea 2 Raw's own model card says it's "not recommended for
inference use directly" — it exists as a base for fine-tuning/LoRA
training (LoRAs trained on Raw are meant to be used on Turbo instead).

Leave the repo field as the pre-filled default and the whole pipeline
downloads and caches automatically on first load (standard `diffusers`
behavior — needs internet access, and for Krea 2 you must accept the
license on the repo's Hugging Face page while logged in before the
download will work). Point it at a local folder under
`input/diffusers_repos/` instead if you've already downloaded a snapshot.

The **Text Encoder override** and **VAE override** fields let you swap an
individual component without touching the rest — e.g. try a different
fine-tuned VAE against the same transformer. The VAE override accepts a
repo id, a local folder, a filename from `input/vae/`, *or* a single
`.safetensors` file (VAEs are self-contained weights). The Text Encoder
override only accepts a repo id or a local folder under
`input/text_encoders/` — these are full instruction-tuned LLMs (Qwen3
variants), and loading one needs its tokenizer alongside the weights,
which a bare `.safetensors` file doesn't carry.

**Anima's repo field is deliberately left blank, not pre-filled.** Its
official repo (`circlestone-labs/Anima`) ships in ComfyUI's split-file
format (separate `diffusion_models/` / `text_encoders/` / `vae/` safetensors,
no `model_index.json`) — `diffusers`' `from_pretrained()` can't load that
layout directly, and there's no confirmed official diffusers pipeline for
Anima as of this writing. If you find or build a diffusers-format
conversion, you can type its repo id in as a best-effort attempt against
`Cosmos2TextToImagePipeline` (the architecture Anima is derived from). One
specific gotcha if you get this far: Anima's text encoder is the **base**
(non-instruction-tuned) Qwen3-0.6B checkpoint, not the standard chat/
instruct variant — using the wrong one loads without error but produces
poor results. If your installed `diffusers` doesn't have a needed pipeline
class yet for any of these three, you'll get a clear message telling you
to `pip install -U diffusers transformers` rather than a cryptic crash.

Generation streams live: a low-res approximate preview updates during
denoising itself (not just between images), a real progress bar tracks
step-by-step progress across the whole batch, and each finished image
saves to `output/images/` and appears in the gallery the moment it's done
— cancelling mid-batch keeps everything already generated.

## Reliability

- **Never destroys a good file.** Every merge/bake/blend/VAE-bake writes to a hidden temp file
  (`.mb_*.partial`, never listed as a model) and only renames it over the target after the
  post-flight NaN/Inf scan passes. A failed or cancelled re-run leaves your previous result untouched.
- **Preflight checks** — RAM and disk space (computed exactly from safetensors headers) are checked
  before any work starts, including the Hugging Face cache drive for repo downloads.
- **Cancellable** — every job has a Cancel button, plus a global **Cancel running job** button in the
  System card that also works after you closed or reloaded the tab the job was started from.
- **Single-flight** — one heavy job at a time process-wide; the lock lives as long as the work does.
- **One model in memory** — loading a model in any tab first unloads whatever another tab still holds, and
  **closing a tab frees its model within a second** (never while a job is still using it).
  Models too big for the free VRAM use CPU offload automatically instead of failing.
- **Generator speed / memory modes** (Generate → Model → *Speed / memory*, chosen when you press *Load model*):
  **Auto** keeps the whole model on the GPU when it fits (and turns on TF32 maths for float32 steps), offloading only when
  it does not; **Fastest** additionally enables cuDNN autotune and channels-last layout and never uses attention slicing
  unless the model would not fit; **Low VRAM** swaps each component (text encoder / UNet or transformer / VAE) onto the GPU
  only while it runs; **Lowest VRAM** streams layer by layer — the smallest footprint, several times slower. Every mode
  escalates to offloading rather than hitting an out-of-memory error, and the final load line tells you which
  strategy was used. VAE slicing/tiling is always on. Needs `accelerate` (already in `requirements.txt`) for the offload
  modes. The planning logic is unit-tested; the actual speed/VRAM numbers depend on your GPU and were not measured here.
- **Crash-safe & self-cleaning** — leftover temp files from a hard-killed run are removed at startup; Gradio's
  preview cache lives in `model_breeder_data/cache` and is cleaned automatically (it used to grow forever in `%TEMP%`).
- **Never stuck** — Hugging Face downloads time out after 30 s of silence, and a second Stop press force-frees a hung task.
- **Windows-aware** — retries renames/deletes that antivirus or Explorer briefly lock, rejects
  reserved names (`CON`, `NUL`…), handles upper-case extensions, UTF-8 everywhere, no browser
  telemetry, no third-party web-font request unless you set `MODEL_BREEDER_WEBFONTS=1`.
- Errors that are bugs are written with their traceback to `model_breeder_data/logs/app.log` (rotating).

## Layer-level merging

The Merge and LoRA bake panels include an advanced **Layer rules** editor.
Block weights remain the recommended starting point; layer rules selectively
override a block’s value for tensors whose complete checkpoint name matches a
glob pattern. Write one rule per line as `pattern = multiplier`; later matching
rules win. For example:

```text
model.diffusion_model.* = 0.25
model.diffusion_model.middle_block.* = 0.70
model.diffusion_model.middle_block.1.* = 0.90
```

For checkpoints, the multiplier replaces the block multiplier and is applied
to the main α blend. For LoRA baking, it replaces the target layer's block
weight; `0` leaves that layer untouched. Rules are saved in the output
metadata (and shown as a table by **Library → Inspect a checkpoint**). Use this only with models from the same
architecture and begin with a small number of broad rules—per-layer edits are much easier to overfit or
destabilize than block merging.

Details worth knowing:

- **Exact meaning of the multiplier.** For a checkpoint merge the strength at a matching tensor becomes
  `α × multiplier` (the **α slider**, not a per-block ratio): `1` is the normal merge, `0` keeps Model A, `2` pushes
  twice as far toward B. For **Sum Twice** and **Triple Sum** the same multiplier also scales β, so `0` keeps Model A
  there too. For **DARE / XDARE** it scales α only — β is a drop *rate* and is never scaled. If you use a per-block
  α ratio, a matching layer rule replaces it for those tensors (the log says so).
- **Patterns must match the complete tensor name** (`*` matches any characters, including dots), e.g.
  `model.diffusion_model.middle_block.*`. A pattern that matches nothing — a typo, or a missing
  `model.diffusion_model.` prefix — is harmless but pointless; the activity log lists how many tensors every rule
  matched and warns (`⚠`) about rules that matched none.
- Lines starting with `#`, or the part of a line after `#`, are comments. At most 500 rules; multipliers must be between
  −3 and 3.
- **SD1.5 note:** the 20-value block vector has nine input and nine output slots (the SDXL layout), so SD1.5's
  `input_blocks.9–11` / `output_blocks.9–11` fall outside it and always get the normal strength. Layer rules can address
  them directly, e.g. `model.diffusion_model.output_blocks.1[0-1].* = 0.5`.
- **LoRA baking:** a rule *sets* the weight for the layers it matches (it replaces the block weight; `0` skips them);
  layers you do not list keep the per-block weights. Non-finite numbers (`nan`, `inf`) are rejected everywhere
  block weights, ratios or strengths are typed.

## Quantization and compact storage

The **Quantize** tab converts standalone `.safetensors` checkpoints (including very large ones: tensors are
streamed one at a time, so the whole model never has to fit in RAM). Pick a mode; the tab explains what can load it.

| Mode | Stored as | ~Size vs FP16 | Output |
|---|---|---|---|
| FP16 / **BF16** | 16-bit floats | 100% | normal checkpoint (`output/checkpoints`) |
| **FP8 E4M3** (direct cast) | `F8_E4M3` weights | ~50% | checkpoint, loaded and up-cast by ComfyUI/Forge-style loaders |
| **FP8 E5M2** (direct cast) | `F8_E5M2` weights | ~50% | same; wider range, less precise |
| **FP8 E4M3 scaled** | FP8 + per-tensor `.weight_scale` + `.comfy_quant` marker (ComfyUI-style layout) | ~50% | archive (`output/quantized`) |
| **NVFP4** | E2M1 4-bit values packed 2/byte, FP8 E4M3 scale per 16 values, FP32 global scale | ~28% | archive |
| **INT4 grouped** | symmetric 4-bit, FP16 scale per 32 values | ~28% | archive |
| **INT8 archive** | INT8 + per-tensor scale | ~50% | archive |

Only large (>= 4096 values) weight tensors with 2 or more dimensions are quantized. Norms, biases, embeddings,
integer tensors and (with **Keep sensitive layers in 16-bit**, on by default) the first/last convs and the VAE stay
16-bit. Tensors whose row length doesn't fit the 16/32-value blocks also stay 16-bit. The log reports the size
change and the relative RMSE error of the quantized tensors, so you can judge the damage before testing images.

Archives are excluded from checkpoint selectors. **Restore a quantized archive to FP16** turns any of them back into
a normal checkpoint, so you can always verify or use the result in a standard loader.

Honest limits: this was validated by round-trip tests (shapes, keys, error bounds) and by reading the files back
with PyTorch/safetensors, not by loading the output in ComfyUI or on Blackwell hardware. The scaled-FP8 layout
follows ComfyUI's convention as documented at the time of writing; NVFP4 block scales are stored row-major rather than
in the hardware-swizzled layout, so use NVFP4 here for compact storage and restore, not as a drop-in runtime file.
GGUF is not offered: it needs a model-family graph and tokenizer metadata that a bare SD checkpoint doesn't carry.

## Security

- The server listens on **127.0.0.1 only** unless you pass `--listen`/`--share`. Anything reachable
  beyond your PC should use `--auth`.
- Legacy `.ckpt`/`.pt` files are pickles and can run code when loaded. They are loaded with
  `weights_only=True`; if that fails the load is **refused** (convert to `.safetensors`) unless you
  opted in with `--allow-unsafe-ckpt`. Prefer `.safetensors`.

## If something doesn't work: run the doctor

```
webui.bat --doctor
```
It reports Python/library versions, whether PyTorch can really use your NVIDIA GPU (the classic Windows
"CPU-only build" trap), disk space, OneDrive/long-path problems, Hugging Face login/reachability, runs the
merge engine on tiny synthetic files, and finally **generates a tiny image with a real `diffusers` pipeline**
(offline, ~10 s) through the app's own generation code. Every line is PASS / WARN / FAIL with the fix next to
it, and the full report is saved to `model_breeder_data/logs/doctor_report.txt` — send that file if you need help.

## Troubleshooting (Windows)

**If `webui.bat` closes immediately or shows an error:** open *Command Prompt* in the project folder
(type `cmd` in the Explorer address bar), run `webui.bat`, and read the message — the window then stays open.
`webui.bat --doctor` (once Python works) checks everything else.

| Symptom | Fix |
|---|---|
| "this is not a complete Model Breeder folder" | you ran it from inside the zip or a partial copy — extract the whole zip first |
| "Windows protected your PC" | the zip came from the internet: *More info* → *Run anyway* (or right-click the zip → Properties → Unblock, before extracting) |
| "Python 3.11 or newer was not found" / `python` opens the Store | install Python from python.org with *Add to PATH*; turn off *App execution aliases* for python.exe |
| Image generation is very slow / "no CUDA GPU detected" | you have the CPU PyTorch: run `webui.bat --reinstall`; update the NVIDIA driver; or set another `TORCH_INDEX_URL` |
| "the virtual environment is broken" | delete the `venv` folder, run `webui.bat` again (happens after a Python upgrade) |
| `WinError 5/32` / "file is in use" | antivirus or Explorer preview holds the file; the app retries for ~30 s — exclude the data folder from real-time scanning |
| Hugging Face download fails with `FileNotFoundError` / very long path | Windows' 260-character limit: set `HF_HOME=C:\hf` in `webui-user.bat` (the app warns about this before loading) |
| The app says a task did not respond to Stop | press **Stop** a second time: it frees the app by force (the stuck task is abandoned); restart if memory looks stuck |
| Out of disk during a Hugging Face download | set `HF_HOME=D:\hf_cache` in `webui-user.bat`. Also enable Windows *Developer Mode* so the HF cache can use symlinks (otherwise it stores duplicate copies) |
| Krea 2: 401 / "gated" | accept the license on the model page, then set `HF_TOKEN` in `webui-user.bat` |
| SD1.5/SDXL single-file load: "could not reach Hugging Face" | diffusers downloads a small reference config once; connect to the internet the first time |
| Port already in use | by default the app picks the next free port; read the URL printed in the console |
| A model "disappeared" from a dropdown | click ⟳; hidden `.partial` files and LoRA/VAE files are intentionally excluded from the checkpoint lists |

## Tests

`webui.bat --test` (or `python -m unittest discover -s tests -v`) runs ~360 self-contained tests on tiny
synthetic checkpoints: all 8 merge modes, LoRA/LoKr/LoHA math, atomic-output and cancellation
guarantees, filename safety, the job lock, launcher logic, the UI renderers/adapters, and a live-server
smoke test.

## Run on Google Colab

```python
!git clone <your repo url> model_breeder_gradio
%cd model_breeder_gradio
!pip install -q -r requirements.txt
!python app.py --share
```
Colab is auto-detected (`share=True` is automatic). To persist results, mount Drive and set
`os.environ['MODEL_BREEDER_DIR'] = '/content/drive/MyDrive/model_breeder_data'` before launching.

## Workspace layout

By default the app creates `./model_breeder_data/` next to `app.py`,
organized into dedicated subfolders instead of one flat `input/` and one
flat `output/`:

```
input/
    checkpoints/       full SD1.5 / SDXL checkpoints (.safetensors, .ckpt)
    loras/              LoRA / LoKr / LoHA files
    vae/                 standalone VAE files
    text_encoders/      local folders for text-encoder overrides
    diffusers_repos/    local diffusers-format snapshots (Z-Image/Krea2/Anima)
output/
    checkpoints/         merge / LoRA-bake / VAE-bake / blend results
    images/               generated images
```

Each folder has its own short `README.md` explaining exactly what belongs
there. The **Files** tab's upload widget has a destination selector — leave
it on **Auto-detect** and it sorts each upload into the right subfolder by
inspecting its contents (the same way the app already tells checkpoints,
LoRAs, and VAEs apart internally), or pick a specific folder to override
that. Override the base location with the `MODEL_BREEDER_DIR` environment
variable (see the Drive example above) — the whole subfolder tree moves
with it.

**These folders are set up automatically — you never have to create them
yourself.** Three ways this happens, all equivalent and all safe to repeat:

1. The delivered project already ships with the full `model_breeder_data/`
   tree on disk (each leaf folder has a short `README.md` explaining what
   goes there — git/zip can't represent a truly empty folder, so that's
   what holds the place).
2. `app.py` calls `setup_workspace()` the moment it's imported, before the
   UI even builds — so even a bare checkout of just the `.py` files (e.g.
   pasted into a fresh Colab cell) gets the full folder tree on first launch.
3. You can also run it explicitly as its own install step, which is useful
   if you want the folders to exist *before* first launch (e.g. to drop
   model files in ahead of time):
   ```bash
   python setup_workspace.py                       # uses the default location
   python setup_workspace.py --dir /custom/path     # or a specific one
   ```
   This respects `MODEL_BREEDER_DIR` the same way `app.py` does, so both
   always agree on where the workspace lives. It never overwrites or
   deletes anything already there — safe to run as many times as you like.

To chain merges (e.g. merge A+B, then bake a LoRA into the result, then
blend that into C), copy or move the desired file from `output/checkpoints/`
into `input/checkpoints/` between steps — this keeps the two folders
unambiguous about "raw ingredients" vs. "results," matching how the
original notebook's Colab cells were organized into separate stages. You
don't strictly have to, though — the Image Generator tab lists checkpoints
from both `input/` and `output/` directly, so a fresh merge is immediately
usable without moving anything.

## Design system

The UI follows Material Design 3: a hand-tuned tonal color system (a
"Synthesis Violet" primary for merge/breed actions, "Catalyst Amber" for
generation/bake actions, both built as full 50–950 tonal ramps), Material's
own Roboto / Roboto Mono type pairing (mono reserved for technical values —
seeds, filenames, block-weight vectors, logs), a rounded shape scale (pill
buttons, 20px card corners, 14px input corners), and soft layered elevation
shadows instead of hard borders. Every tab is broken into labeled Material
surface cards instead of one long scrolling form, with a Material-style
top app bar and underline-indicator tabs. See `theme.py` for the full token
system if you want to reskin it — it's a self-contained `gr.Theme` plus one
CSS string, decoupled from the app logic in `app.py`.

## Files in this project

- `webui.bat` / `webui-user.bat` — Windows launcher (finds Python, nothing else) and your settings
- `launcher.py` — cross-platform bootstrap (creates the venv, CUDA-torch install, dependency hashing, workspace, start)
- `app.py` — Gradio UI and wiring · `engine.py` — merge/bake/VAE/metadata/generation engine (no UI code)
- `guards.py` — resource preflight, cancellation, job lock, atomic file ops, input sanitising
- `theme.py` — design system (tokens, light/dark, components)
- `ui_parts.py` — pure HTML renderers (progress bar, status chips, block-weight chart, library) · `setup_workspace.py` — creates the folder tree
- `webui.sh` / `webui-user.sh` — Linux/macOS launcher · `requirements.txt` · `tests/`
- `CRITIQUE.md` — the file-by-file audit behind this release · `docs/CRITIQUE_history.md` — the earlier audit rounds

## License

MIT — see [`LICENSE`](./LICENSE). This project's own code is freely usable;
it doesn't grant any rights to the model weights you merge, bake, or
generate with — those remain under whatever license each model's own
publisher attaches to it (check the model card before redistributing
anything you produce with this tool, especially the gated Krea 2 repos).


### Block-weight presets and live monitor
- The checkpoint and LoRA block-weight dropdowns now have 17 / 15 presets (light/strong blends, details-only, structure-only,
  early/deep layers, gradients, bell curves, text-encoder variants). Choosing **Custom** keeps whatever you typed.
- The header status bar refreshes every second (RAM, CPU load, VRAM, GPU load) and no longer waits behind a running job.
  GPU load comes from `nvidia-smi` and is simply omitted when unavailable.

### Stop and Quit
- **Stop** (header, always visible; also under each Run button while a job runs) cancels the running job at its next safe point;
  press it again after a few seconds to force-free the app if the job is stuck.
- **Quit app** (red, header) asks for confirmation, cancels any job, frees the GPU and ends the whole process, which is the
  guaranteed way to release all RAM/VRAM. It is refused when the app is reachable from other machines without a login;
  add `--auth user:password`, or set `MODEL_BREEDER_ALLOW_QUIT=1`, to enable it there (e.g. a Colab share link).

### Start-up splash and warm-up
- The first load of the page shows an animated splash (about 3-4 s; a quicker one on reloads in the same tab). Its steps follow real
  milestones: styles/fonts ready, interface rendered, and the background warm-up.
- The warm-up (`warmup.py`) imports diffusers and its pipeline classes in a background thread right after start, so the first
  **Load checkpoint** no longer stalls for several seconds. It is skipped when under 6 GB RAM is free, and a failure is harmless.
  The header shows a "Warming up…" chip meanwhile; merging works during it.
- Switches: `?nosplash` in the URL, `MODEL_BREEDER_SPLASH=0` (no splash), `MODEL_BREEDER_WARMUP=0` (no warm-up).
  The splash honours "reduce motion" and always ends after 10 s at the latest.

### Merge-quality tools
- **Preserve weight strength** (Weighted Sum, Sigmoid, Sum Twice, Triple Sum): blending different weights shrinks them, which can
  look washed-out. This rescales each blended matrix back to the average magnitude of A and B (capped at 1.5x, matrices only).
- **TIES merge** (method list): trims each model's change from A, resolves conflicting directions, then combines. Model C is optional;
  with C it merges two fine-tunes of A with less interference. β = fraction of the smallest changes dropped (0.5-0.8 is a good start).
- **Smart suggestion** (Per-block weights): reads A and B once, charts how different each block is and proposes block weights that
  lean conflicting blocks toward A. One click copies them into the weights box. A starting point, not an oracle.
- **Merge health report**: after a merge, each block is compared with both parents (weaker/stronger than both, zeroed tensors).
  Switch off with "Check the result against A and B after merging".
- **SDXL FP16 VAE warning**: logged when an SDXL result is saved as FP16 with no VAE chosen.
- **Reuse a recipe**: pick a merged file and every setting stored in it (method, alpha, beta, block weights, layer rules, ratios,
  seed, options, models) is loaded back. Files from older versions lack alpha; that is reported.
- **Compare checkpoints** (Generate tab): same prompt, settings and seed through A, B and the merge, one model in memory at a time.
  Filled in automatically after a merge. It unloads the model you have loaded.

## Settings tab

Open **Settings** to restyle the interface. Changes apply instantly (no reload, nothing you typed is lost) and are
remembered in your browser and in `ui_settings.json` inside the data folder (so a new Colab link keeps them):
theme mode (Light / Dark / System), accent colour (presets or a custom colour), corner roundness, text size, font,
page width, which header items to show (status, warm-up, RAM, CPU, GPU memory, GPU load, Stop, Quit, tagline),
sticky header, reduced animations and the start-up splash. Small animations (buttons lift on hover and press in on click, tabs and panels rise into place, accordions and dropdowns drop open, notices and toasts slide in, ticks pop) are all under 0.3 s and switch off with **Reduce animations** or your system's reduced-motion setting. "Reset all settings" restores the defaults.

### App lock (Settings → Security)

Require a **passcode** (4–16 digits), **password** (6–128 characters) or **pattern** (4–9 different numbers drawn on a keypad-style pad,
7 8 9 / 4 5 6 / 1 2 3; you can also type the digits on the numpad) before anyone can open the app. Optional auto-lock after
5–60 idle minutes (never interrupts a running job). A **Lock** button appears in the header while the lock is on. Changing or turning
off the lock needs the current secret. Wrong guesses cause longer and longer waits. The secret is stored only as a salted hash in
`security.json`. Forgot it? Run `python app.py --reset-lock` on the machine that runs the app. Details and limits: `docs/APP_LOCK_DESIGN.md`.

### Language, About, Library clean-up and other small things

- **Language** (Settings → Appearance): English, Español, Français, Deutsch, Português (Brasil), Italiano, Русский, 简体中文, 日本語, 한국어, हिन्दी.
  Labels, buttons, tabs, dialogs, the lock screen and most help texts are translated in the browser, so switching is instant and
  English is restored exactly. Text without a translation (logs, error messages, file and model names, some long help
  paragraphs) stays in English. The translations are machine-quality, not professionally reviewed. To fix or add a line, edit
  `i18n_data.txt` (one English text per line, then the ten translations, separated by ` ¦ `; `{}` marks a value).
- **About (?)** in the header opens a card with version, features, tips and your system (Python, GPU, PyTorch, workspace). Name,
  version and credit are constants at the top of `dialogs.py`.
- **Check for updates / Update now** (in About): press the button and the app asks GitHub Releases whether a newer version exists. If so it shows the notes and an **Update now** button. That opens a full-screen *Updating* window with live, measured progress: bytes downloaded with speed and time left, every file checked (checksum and syntax), a backup of the files it will replace, the files written one by one, a live `pip` log if `requirements.txt` changed, and finally **Restart now** (the page reloads itself when the new version is up). Your models, settings and `webui-user.*` are never touched; a failed update puts the old files back. Nothing is checked or downloaded unless you press the button; the *Download zip* button is still there for a manual update. Not available when the app is reachable from other machines without a login, and not auto-restarted on Colab.
- **Quit app** and file deletion use an in-app confirmation dialog (Esc cancels) instead of the browser's own pop-up.
- **Library → Delete files** removes models, LoRAs, VAEs, merges, quantized files or images from the workspace after a confirmation
  that lists them. Only files directly inside the workspace folders can be deleted (no sub-folders, links or README), and not while a job runs.
- **Right-click is disabled** inside the app (a deterrent only; Ctrl+V still pastes). Toasts and notices also animate in.

## LoRA quality tools (Merge → LoRA)

- **Analyse LoRAs** – per-block impact map, rank, alpha/rank and how many modules matched; nothing is written.
- **Live prediction** – how much the bake will change the weights it touches (Gentle / Strong / Very strong), updated as you move sliders.
- **Suggest strength** – flattens spiking blocks and, if still strong, scales the weights.
- **Stack check, Equalise stack, Resolve clashes** – warns when two LoRAs fight (or add up), evens out their loudness, and optionally turns the weaker one down in clashing blocks while baking.
- **Bake check** – after baking, measures how far the checkpoint moved and flags burnt/saturated values.
- **Preview strengths** – same-seed images of the base and the LoRAs at several strengths (temporary files, one at a time).
- **Reuse a recipe** – reloads base, LoRAs, weights and block weights from a baked file.

The Gentle/Strong/Very strong limits (12% / 25% change) are rules of thumb, not measured limits.

## Audit

`AUDIT.md` lists what was checked in the last full audit (static checks, malformed-file, merge-matrix, handler, parser,
settings, LoRA and layout fuzzing), every defect found, and how each was fixed.

## Known limits

- **Beta.** Developed and tested on CPU only. Real GPU runs, Windows launchers and quantized files loaded in ComfyUI/Forge
  have not been verified by the author. Please open an issue with your OS, GPU and the Activity log text if something breaks.
- **Translations** are machine-quality and cover labels, buttons and dialogs, not logs, errors or long help texts. Corrections
  are welcome: edit `i18n_data.txt` and open a pull request.
- **App lock and right-click block** keep casual users out; they are not strong security. If you expose the app with
  `--listen` or `--share`, also use `--auth user:password`.
- **Model licences:** a merged or quantized model inherits the licence terms of the models it was made from. Check them
  before sharing or selling the result.
- Downloading generator weights needs access to Hugging Face.

## Credits and licence

Model Breeder is released under the MIT licence (see `LICENSE`), © 2026 ParadiseLAB. It is built on
[Gradio](https://gradio.app), [PyTorch](https://pytorch.org), [diffusers](https://github.com/huggingface/diffusers),
[transformers](https://github.com/huggingface/transformers) and [safetensors](https://github.com/huggingface/safetensors),
each under its own licence. Stable Diffusion and other model names belong to their owners.

## For maintainers: publishing an update

1. Raise `APP_VERSION` in `dialogs.py` (for example `'2.1'`) and add the changes to `CHANGELOG.md`.
2. On GitHub: Releases → Draft a new release → tag it with the same number (`v2.1`), paste the notes, optionally attach your own zip
   (otherwise GitHub's automatic source zip is offered), and publish. Pre-releases are included in the check.
3. Users who press **Check for updates** in About now see the new version and can install it with **Update now**. The release zip must contain `app.py`, `dialogs.py`, `updates.py` and `requirements.txt` (GitHub's automatic source zip does). The repository checked is `UPDATE_REPO` in `updates.py`.
