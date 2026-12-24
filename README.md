# 🧬 Model Breeder

<p align="center">
  <b>Merge checkpoints, bake LoRAs and VAEs, shrink models and generate images, all on your own PC.</b>
</p>

<p align="center">
  <a href="../../archive/refs/heads/main.zip"><img alt="Download ZIP" src="https://img.shields.io/badge/%E2%AC%87%20Download%20ZIP-latest%20version-6d5efc?style=for-the-badge"></a>
  <a href="../../releases"><img alt="Releases" src="https://img.shields.io/badge/Releases-v3.5%20beta-f5a524?style=for-the-badge"></a>
  <a href="../../releases"><img alt="Total downloads" src="https://img.shields.io/github/downloads/obsessionparadise/model-breeder-gradio-main/total?style=for-the-badge&label=downloads&color=6d5efc"></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-6d5efc"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
  <img alt="visitors" src="https://api.visitorbadge.io/api/visitors?path=obsessionparadise%2Fmodel-breeder-gradio-main&label=visitors&countColor=%236d5efc&style=flat">
</p>

<p align="center"><img alt="Model Breeder start screen" src="docs/screenshots/00-start.png" width="640"></p>

Model Breeder is a local web app for Stable Diffusion model work. It supports **SD 1.5, SDXL, Pony, Illustrious,
Z-Image Turbo, Krea 2** and **Anima** (experimental), on Windows, Linux, macOS and Google Colab.

It is in **beta**. Keep a backup of models you care about.

## What you can do

| | |
|---|---|
| **Merge** | 9 merge methods, 20 block weights with a live chart, per-layer rules, optional VAE bake |
| **Bake LoRAs** | Up to 12 LoRA / LoKr / LoHA files in one pass, negative weights allowed, clash check |
| **Generate** | Live preview, size tiles, 26 schedulers, low-VRAM modes, gallery with recipes |
| **Quantize** | BF16, FP8, NVFP4, INT4 and INT8, with an error report and restore to FP16 |
| **Library** | Drag-and-drop sorting, one-click delete, download from Civitai or Hugging Face links |
| **Settings** | Themes, accent colours, 11 languages, app lock, in-app updates, SSD write care |

A merge never overwrites a good file with a broken one: results are written to a temporary file, checked for
NaN/Inf values, and only then given their final name.

## Install

### You need

- **Windows 10/11** (or Linux / macOS)
- **Python 3.12**, 64-bit (3.11 also works; 3.10 does not)
- **8 GB RAM** or more, and about **15 GB of free disk** for the first install, plus room for your models
- An **NVIDIA graphics card** for fast image generation. Merging works without one.

### Windows

1. Install [Python 3.12](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.
2. Download the zip from [**Releases**](../../releases) and use **Extract All** to a short folder outside OneDrive,
   for example `C:\ModelBreeder`.
3. Double-click **`webui.bat`**. If Windows shows *"Windows protected your PC"*, click **More info**, then **Run anyway**.

The first start downloads several GB and takes a while. After that it opens in seconds at `http://127.0.0.1:7860`.

### Linux / macOS

```bash
chmod +x webui.sh
./webui.sh
```

### Google Colab

```python
!git clone https://github.com/obsessionparadise/model-breeder-gradio-main.git
%cd model-breeder-gradio-main
!pip install -q -r requirements.txt
!python app.py --share
```

## First steps

1. Open **Library** and drop in your model files. They are sorted into the right folders for you.
2. Open **Merge**, pick **Model A** and **Model B**, keep *Weighted Sum* at `0.5`, and press **Merge**.
3. Open **Generate**, pick the new file, press **Load model**, type a prompt and press **Generate**.

The full walkthrough is in the [user manual (PDF)](docs/Model-Breeder-User-Manual.pdf). It was written for v2.5, so
newer features are not in it yet.

## Screenshots

| Merge checkpoints | Bake LoRAs |
|---|---|
| ![Merge checkpoints](docs/screenshots/01-merge-checkpoints.png) | ![Bake LoRAs](docs/screenshots/02-merge-lora.png) |
| **Size tiles** | **Quantize** |
| ![Size tiles in the Generator](docs/screenshots/03-generate.png) | ![Quantize](docs/screenshots/04-quantize.png) |
| **Library** | **Settings** |
| ![Library](docs/screenshots/05-library.png) | ![Settings](docs/screenshots/06-settings.png) |

## Where your files go

Everything lives in `model_breeder_data/` inside the app folder.

| Folder | What goes there |
|---|---|
| `input/checkpoints/` | SD 1.5, SDXL, Z-Image, Krea 2 and Anima models |
| `input/loras/` | LoRA / LoKr / LoHA files |
| `input/vae/` | VAE files |
| `input/text_encoders/` | Qwen text encoders (Z-Image, Krea 2, Anima) |
| `output/checkpoints/` | Your merges and baked models |
| `output/images/` | Generated images |
| `output/quantized/` | Quantized archives |

To keep models on another drive, set `MODEL_BREEDER_DIR` in `webui-user.bat`.

## Z-Image, Krea 2 and Anima

These run from **three files on your PC**. Nothing is downloaded. Pick the architecture in **Generate**, then choose:

| Architecture | Model | Text encoder | VAE | Steps / CFG |
|---|---|---|---|---|
| Z-Image Turbo | your Z-Image file | `qwen_3_4b.safetensors` | `ae.safetensors` | 9 / 0.0 |
| Krea 2 Turbo | your Krea 2 Turbo file | `qwen3vl_4b.safetensors` | `qwen_image_vae.safetensors` | 8 / 0.0 |
| Krea 2 Raw | your Krea 2 Raw file | `qwen3vl_4b.safetensors` | `qwen_image_vae.safetensors` | 52 / 3.5 |
| Anima | your Anima file | `qwen_3_06b_base.safetensors` | `qwen_image_vae.safetensors` | 40 / 5.0 |

Use BF16 or FP16 files. "fp8 scaled" and GGUF files are not supported. A list showing **None** means no suitable
file is in that folder yet.

## Settings you may want

Edit **`webui-user.bat`** (or `webui-user.sh`), never `webui.bat`.

| Put in `COMMANDLINE_ARGS` | Effect |
|---|---|
| `--inbrowser` | Open the browser when ready |
| `--port 7865` | Use a fixed port |
| `--listen` | Allow other devices on your network |
| `--share` | Create a public `gradio.live` link |
| `--auth user:password` | Require a login. Always use it with `--listen` or `--share` |

| Other setting | Effect |
|---|---|
| `TORCH_INDEX_URL` | PyTorch build to install. With an older NVIDIA driver try `cu126` or `cu124`, then run `webui.bat --reinstall` |
| `MODEL_BREEDER_DIR` | Folder for your models and results |
| `HF_HOME` | Folder for Hugging Face downloads |

## Updating

Open **Settings → Updates**. Your models, results and settings are kept. To update by hand, extract the new release
over your folder.

## Troubleshooting

Start with the doctor. It checks your PC and tells you what to fix:

```
webui.bat --doctor
```

| Problem | Fix |
|---|---|
| The window closes at once | Open Command Prompt in the app folder and run `webui.bat` to read the message |
| "This is not a complete Model Breeder folder" | Extract the whole zip first |
| Python was not found | Reinstall Python with **Add python.exe to PATH** ticked |
| "No CUDA GPU detected" or very slow images | Update the NVIDIA driver, then run `webui.bat --reinstall` |
| Out of memory while generating | Choose **Low VRAM** under *Speed / memory* |
| "The virtual environment is broken" | Delete the `venv` folder and run `webui.bat` again |
| A model is missing from a list | Press the refresh button next to the list |
| SDXL file: "could not reach Hugging Face" | Connect to the internet once, so a small config file can be fetched |

`check-system.bat` checks your PC before installing, without changing anything.

## Safety

- The app is reachable from **your PC only** unless you add `--listen` or `--share`.
- `.ckpt` and `.pt` files can run code when opened. Unsafe ones are refused. Prefer `.safetensors`.
- API keys saved by the download hub are plain text in `model_breeder_data/api_keys.json`. Do not share that file.

## Help, changes and licence

- Found a bug? [Open an issue](../../issues) and attach `model_breeder_data/logs/doctor_report.txt`.
- See what changed in the [changelog](CHANGELOG.md).
- [MIT licence](LICENSE), made by **ParadiseLAB**. Built with [Gradio](https://gradio.app),
  [PyTorch](https://pytorch.org), [diffusers](https://github.com/huggingface/diffusers),
  [transformers](https://github.com/huggingface/transformers) and [safetensors](https://github.com/huggingface/safetensors).

Model licences still apply to the models you merge or use. Check them before sharing results.
