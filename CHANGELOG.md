# Changelog

## 3.5
- **New start screen** — no logo. A bold **Model Breeder** rolls up into the real start-up steps and back, above the DNA progress bar.
- **DNA progress bars inside the app** — merge, bake, quantize, download and the other job bars are now the two winding strands.
- **Size tiles** — the Generator's size list is now a grid of frames showing each shape, its ratio and its pixels.
- **Fix: clip skip burnt pictures on SDXL, Pony and Illustrious** — the value went one layer too deep. It now follows Forge: 1 and 2 give the normal picture, 3 goes one layer deeper. SD 1.5 is unchanged.
- **Fix: the finished picture flashed under the loading animation** for a moment before taking its place.
- **Fix: empty Model file / Text encoder / VAE lists** now show **None** instead of behaving like a blank text box.
- Quieter console: the `requires torchvision` notices from transformers are hidden (the fallback they describe is what the app uses).

## 3.1
- **Z-Image, Krea 2 and Anima now generate from local files only.** Pick **Model file**, **Text encoder** and **VAE** from your own files (or paste a full path). The Hugging Face repo field and the "Components" panel are gone, and nothing is downloaded. The tokenizers ship with the app.
- **Anima can now generate** in the app (experimental).
- **Text encoders** are listed in the Library, sorted there automatically on upload, and available as a destination in the Download hub.

## 3.0
- **Generate with your own Krea 2 / Z-Image files** — a new **Model file** list in the Generator loads your merged or baked transformer. The Hugging Face repo then only supplies the text encoder, VAE and settings; its large model file is not downloaded. Wrong-type and scaled-fp8 files are refused before anything is unloaded, and free memory is checked first.
- **Download hub** (Library → Download hub) — paste a Civitai (.com or .red), Hugging Face or direct https link. Built-in downloader with resume, Stop, checksum check and automatic sorting; optional saved API keys.
- **One-click delete** — a bin icon appears when you point at a file in the Library. It asks permission once; "Ask again before one-click delete" takes it back.
- **More schedulers** — 26 in the list (DPM++ variants, Euler trailing for Turbo / Lightning models, Heun, LMS, KDPM2, DEIS, PNDM and more).
- **Notification sound** — a built-in chime for success, warning and error, with an off switch and volume in Settings.
- **New update screen** — rolling status text over two winding progress strands, automatic restart, and a new tab for the updated app when you run it on your own computer.
- **Fixes** — a model that failed to load no longer throws away the one already loaded; a job started while an update installs is no longer killed by the restart.

## 2.7
- **Icons instead of words** — the main tabs (Merge, Generate, Quantize, Library, Settings), the sub-tabs, the Checkpoints / LoRA / VAE switch, the Eco / Balanced / Turbo / Extreme pills and the Stop / Quit / run buttons now carry small line icons drawn for Model Breeder. They follow your theme and accent colour and never replace the text, so translations keep working.
- **Launcher icons** — Windows cannot put an icon on a `.bat` file itself (only on a shortcut). The launcher now creates the icon shortcuts (Model Breeder, Check System, Launch Settings) on the next start even if you arrived through an in-app update, and **Settings → General → Shortcuts with icons** creates them on demand (optionally on the Desktop). Use the shortcut instead of `webui.bat` to see the icon.
- **Fix: crash when a LoRA weight box was cleared** — emptying the little number box next to a weight slider made Gradio fail before the app saw it (`Expected a float, but the value passed … was None`). An empty box now simply means the slider's starting value.
- **Krea 2 / Z-Image / Anima audit fixes** — Quantize keeps the modulation, embedder, time/text-MLP and adapter tensors of these models at full precision; the Generator explains in plain words why a single Krea 2 / Z-Image / Anima file cannot be loaded there (use the Architecture dropdown / ComfyUI); the model note under the pickers now says that the named block-weight presets were designed for SDXL.
- Quieter console: the harmless diffusers `upcast_vae` deprecation notice is hidden.

## 2.6
- **Merge and bake Krea 2, Z-Image and Anima** — the Checkpoints and LoRA tabs now work on these three, in addition to SD 1.5, SDXL and Illustrious. The app recognises the model type from the file, shows it under the pickers, refuses mixed or unsuitable pairs with a plain message, and saves the result as BF16 (the models' native precision). All 20 block-weight slots work (IN, B01–B18, OUT), so recipes, presets, layer rules and the "suggest" tools keep working.
- **LoRA baking for the new models** — understands ComfyUI, ai-toolkit/PEFT, kohya, diffusers and fused-qkv LoRA files, reports how far the weights really moved, warns when a LoRA only partly fits and stops (instead of silently doing nothing) when it does not fit at all.
- **LoRA analysis and clash detection** now work on these models too.
- Compare A vs B, the merge health report and the bake check use the right block names for these models.
- Final blend and VAE bake say clearly that they are not for these models.
- Scaled-fp8 files are refused (they cannot be merged correctly).
- New `docs/ARCH_NOTES.md` with the research behind this. Limit: tested on tiny real models built from the diffusers classes, not on the full-size weights.

## 2.5
- **Tidy folder layout** — the program files now live in `core/`, helper scripts in `tools/`, documents in `docs/` and icons in `assets/`. The top folder keeps only the launchers (`webui.bat`, `webui.sh`, `check-system.bat`, `check-system.sh`), the README, licence and requirements. Your `model_breeder_data` folder does not move. An in-app update from 2.4 tidies the old loose files for you.
- **System check before any download** — `check-system.bat` / `check-system.sh` (also `webui --check`) look at Python, free disk space, RAM, graphics card and driver, the install folder and the internet, and say plainly what to fix. The launcher runs the same check automatically before the first install and stops if something would make the install fail (`--skip-check` to override).
- **Icons** — the launchers now come with icons: the first install creates shortcuts (Model Breeder, Check System, Launch Settings) that carry them; `webui.bat --shortcuts` recreates them and `--desktop-shortcut` adds one to the Desktop. (Windows cannot put an icon on a `.bat` file itself, only on a shortcut.)
- **Settings → Updates** — the update section moved out of the About window into its own sub-tab in Settings. It shows the newest version at the top and every release since the first one; click a version to open or close its release notes. Works offline from the local changelog.

## 2.4
- **Memory (RAM) option** (Settings) — "Reduce heavy RAM use" gives memory back to Windows while merging, baking and quantizing and when a job ends, and can unload the idle image model after 5, 10 or 30 minutes. Results are unchanged.
- **Plain-English user manual (PDF)** for the whole application, in `docs/`.
- Fix: the empty gallery placeholder no longer leaves a big gap under the blurred live preview.
- Fix: removed the empty "Show details" box from the update window.
- Merge health report: the last column is now "Size vs weaker parent" with a short explanation (about 100 % is healthy; 101–103 % is normal, only below about 85 % or above about 125 % is flagged).

## 2.3
- **Generate → Generator / Gallery** — the Generate tab now has two sub-tabs. Every picture is saved with its recipe inside the PNG (prompt, negative prompt, steps, CFG, seed, size, sampler, model, clip skip, architecture, speed mode) in the standard "parameters" text that other tools also read, plus a Model Breeder JSON block. The **Gallery** lists your generated pictures newest first; click one to see it full size with its prompt and settings, and press **Use these settings in the Generator** to reuse them.
- **Live stage while generating** — the 0–100 % bar is gone. The picture being made now appears blurred and gently moving, with the percentage in the middle.
- **LoRAs: Add another LoRA** — press the button under LoRA 4 to add more (up to 12) to the same merge; strength sliders, suggestions, equalise, prediction, preview, bake and recipes all include them.
- **New notifications** — cleaner cards with a coloured icon, a thin edge in the message colour and a timer line; long messages now show in full instead of being cut off, and stacked messages read as a tidy list.

## 2.2
- **Resource modes** — Eco, Balanced, Turbo and Extreme (header and Settings). Real effects: CPU threads, Windows process/I-O priority, disk flush batch size, header refresh rate, animations (Eco) and cuDNN auto-tuning (Extreme). Each mode has its own accent colour (can be turned off).
- **Device Care** (Settings) — live disk write/read speed of the app, a persistent log of the model data it writes (session / today / 7 days / total), a "this run will write about X GB" notice before merges and bakes, an optional daily write budget, optional write pacing (Gentle 120 MB/s, Protective 50 MB/s, Custom) and a low-RAM warning (memory spilling to the SSD). Pacing never changes the written file.
- **New DNA logo mark** — generated geometry (symmetric strands, real over/under crossings, base-pair rungs), used in the header, About and splash.
- **New start-up screen** — logo on the left; on the right the real start-up processes with measured times (workspace, libraries, warm-up, interface…) above a progress bar that follows them.

## 2.1 — first public release (beta)
- Merge: checkpoints (8 methods, per-block weights with presets, VAE baking), LoRA baking (up to four, with analysis, stack check, strength suggestion, bake check, strength preview) and VAE baking.
- Generate: SD 1.5, SDXL, Z-Image, Krea 2 and Anima, with speed / low-VRAM modes.
- Quantize: INT8, BF16, FP8 (E4M3/E5M2, scaled), NVFP4 and INT4, with restore.
- Library: drag-and-drop sorting, disk usage and file deletion with confirmation.
- Settings: theme, accent, shape, text size, font, width, header items, animations, 11 languages.
- App lock: passcode, password or numpad pattern (Settings → Security).
- About (?) card, in-app confirmation dialogs, animated toasts and notices, right-click disabled.
- About → Updates: manual "Check for updates" against the GitHub Releases of this repository, with release notes, **Update now** (live in-app updater: download, verify, backup, install, libraries, restart) and a plain zip download.
- Accent colour now reaches every component (Gradio re-scoped the theme tokens, so many parts stayed indigo).
- Full code audit (see AUDIT.md) and 360+ self-tests.

Known limits: see the README section "Known limits".
