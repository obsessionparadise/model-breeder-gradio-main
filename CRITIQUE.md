# Model Breeder — File-by-File Audit (this release)

Method: every file in the uploaded package was read in full, compiled, and then exercised.
Severity: **S1** = app cannot work / data loss / security · **S2** = wrong results or serious
reliability · **S3** = robustness / quality. All findings below are fixed unless marked *open*.

## Verdict on the package as uploaded

**It could not start.** `guards.py` contained a `SyntaxError` and `app.py` called a function
(`guards.atomic_copy_into`) that did not exist. An automated edit had pasted the same
"safe_copy_into" block **22 times** into `guards.py` (1,743 lines, ~500 of them real), including
orphaned fragments at module level, and left half-applied changes in `app.py`. The previous
`CRITIQUE.md` (81 KB) described these files as verified and tested; that claim did not hold.
The README itself admitted the `.bat` launcher had never been executed.

## `guards.py` — rebuilt

| ID | Sev | Finding | Fix |
|---|---|---|---|
| G1 | S1 | Syntax error; 22 duplicated/orphaned blocks; incomplete `__all__`; missing `atomic_copy_into` | Rebuilt cleanly from the real content |
| G2 | S2 | Injected `validate_filename` allowed only `[A-Za-z0-9_.-]` — rejected normal names like `model (1).safetensors` and every non-English name | Removed; `safe_filename` keeps Unicode letters, spaces, parentheses |
| G3 | S2 | Windows: reserved names (`CON`, `NUL`, `COM1`…), trailing dots/spaces, over-long names not handled | `safe_filename` handles all |
| G4 | S2 | Windows: `os.replace`/`unlink` fail with `PermissionError` while Defender/indexer scans a fresh multi-GB file | `replace_with_retry`, `unlink_quiet` (back-off ≈30 s) |
| G5 | S2 | Output-size estimate was a flat ×1.05; an fp16→fp32 merge needs ×2 | Exact estimate from safetensors headers |
| G6 | S2 | `read header` trusted the first 8 bytes: a non-safetensors file could request a multi-GB read | Bounded `read_safetensors_header` (raises `ValueError`) |
| G7 | S2 | HF cache lookup used the wrong env-var precedence; download preflight counted every alternative weight format and could wrongly block | Uses `huggingface_hub`'s own value; filters duplicate formats; hard-blocks only at 60 % |
| G8 | S2 | A job whose tab was closed could never be cancelled | `JobLock` remembers the running `CancelToken`; `cancel_current()` |
| G9 | S3 | No cleanup of temp files after a hard kill | `purge_stale_partials()` at startup |
| G10 | S3 | `clamp` mishandled `NaN`/`inf`; RAM probe had no Windows fallback if psutil missing; status HTML unescaped | Fixed (`ctypes` fallback, `html.escape`) |
| G11 | S3 | `safe_child` via `.resolve()` would reject symlinked/junctioned model folders | Lexical check instead |

## `engine.py` — patched (≈2,060 lines; all tests below)

| ID | Sev | Finding | Fix |
|---|---|---|---|
| E1 | S1 | Merge wrote straight to the final path; a failed/cancelled **re-run deleted the previous good file**, and the half-written file appeared in model dropdowns | All 4 writers use hidden `.partial` temp + atomic rename after the NaN scan |
| E2 | S2 | **LoHA scale used the output dimension** instead of the rank (`alpha / w1a.shape[0]`) | `alpha / w1b.shape[0]` (matches LyCORIS/ComfyUI) |
| E3 | S2 | **LoKr multiplied the delta by raw `alpha`** (often 16–128×) | `alpha/rank` only for low-rank factors, else 1.0 |
| E4 | S2 | Unknown/rare dtypes (`U32`, `I16`…) defaulted to 2 bytes → silently corrupt header offsets; zero-size tensors mis-sized | Complete table; `_nbytes` raises on unknown dtype |
| E5 | S2 | Any checkpoint with "vae" in its filename was classified as a VAE and hidden from checkpoint lists | Classified by tensor names first |
| E6 | S2 | Upper-case extensions (`.SAFETENSORS`, common on Windows) listed but then rejected | Case-insensitive everywhere |
| E7 | S1 (security) | Failed `weights_only` load silently fell back to arbitrary-code pickle loading | Refused unless `--allow-unsafe-ckpt`; also covers `.pt/.pth/.bin` |
| E8 | S2 | LoRA file handles leaked if opening a later LoRA failed (locks files on Windows) | `ExitStack` ownership |
| E9 | S2 | `unload()` copied the whole model VRAM→RAM before discarding it (can exhaust RAM; breaks offload) | Just drop references |
| E10 | S2 | A new page load + "Load" stacked another multi-GB pipeline per tab, never freed (**memory leak**) | One resident pipeline process-wide (WeakSet eviction) |
| E11 | S2 | Models larger than free VRAM failed with OOM | Automatic `enable_model_cpu_offload` |
| E12 | S2 | fp16 on bf16-trained DiT models (Z-Image/Krea/Anima) → black/NaN images | bf16 where supported |
| E13 | S3 | Attention slicing forced on all GPUs (10–30 % slower) | Only on CPU / <8 GB VRAM |
| E14 | S3 | `torch_dtype`/`dtype` kwarg churn (transformers 5.x); gated-repo and offline errors were raw tracebacks | Compat loader; friendly messages |
| E15 | S3 | `topk(k≈n)` in CLIP-XOR mask materialised up to 9× the tensor | `kthvalue` |
| E16 | S3 | Preflight scan not cancellable; `bake_vae` wrote no metadata; non-float VAE tensors broke header; `exp` overflow in sigmoid merge | Fixed |
| E17 | S2 | Live-log runners re-yielded unchanged snapshots 5×/s → Gradio re-encoded the whole image gallery constantly (CPU + temp-dir growth) | Yield only on change (+10 s keep-alive), coalesced events, log cap |
| E18 | S3 | Header lookups re-read for every dropdown refresh | LRU cache keyed by (path, mtime, size) |

## `app.py` — rewritten around the original UI

| ID | Sev | Finding | Fix |
|---|---|---|---|
| A1 | S1 | Called nonexistent `guards.atomic_copy_into`; unreachable duplicate code after `return` | Rewritten |
| A2 | S1 (security) | **Bound `0.0.0.0` by default** (README said localhost-only): unauthenticated LAN exposure of a file-writing app, plus Windows Firewall prompt | Default `127.0.0.1`; `--listen`, `--auth`, warning when exposed without login |
| A3 | S2 | Upload capped at 500 MiB — blocks almost every real checkpoint (2–7 GB) | No cap; Gradio's temp copy is *moved*, not duplicated; never overwrites (`name (1)`) |
| A4 | S2 | After a merge, Model A's dropdown was replaced with *output* files that don't exist in `input/` | Removed; generator/metadata dropdowns refresh automatically |
| A5 | S2 | LoRA stage file (`_stage_*.safetensors`) was visible/selectable during bake | Hidden `.partial`, always cleaned |
| A6 | S2 | Same seed twice overwrote the earlier PNG | Timestamped, collision-proof names |
| A7 | S2 | Fixed port 7860: a leftover instance blocks start-up | Auto-selects a free port |
| A8 | S3 | Log file handle opened at import, never rotated (locked on Windows); emoji could raise in cp1252 | Lazy rotating UTF-8 handler; tracebacks logged |
| A9 | S3 | Empty number box (`None`) raised `TypeError`; model names joined into paths without checking | `_as_float`, `safe_child` |
| A10 | S3 | Dropdown choices only existed after the page-load event | Filled at build time |
| A11 | S3 | Windows asyncio `WinError 10054` tracebacks on tab close | Filtered |
| A12 | S3 | Telemetry on; HF symlink warning spam | Disabled via env |

## `webui.bat` / `webui-user.bat` — rewritten

| ID | Sev | Finding | Fix |
|---|---|---|---|
| W1 | S1 | **LF-only line endings** (cmd.exe mis-parses labels/blocks) and non-ASCII bytes; never executed | CRLF + pure ASCII; `.gitattributes` enforces `eol=crlf` |
| W2 | S1 | `pip install torch` on Windows installs a **CPU-only** build | `launcher.py` detects NVIDIA and installs the CUDA build, then verifies |
| W3 | S2 | `for %%a in (%*)` split arguments on `=`/`,`/`;`; Microsoft-Store `python` stub accepted as Python; no bitness/version check | Thin batch + tested Python launcher; stub rejected by actually running it |
| W4 | S3 | Hash via `certutil` parsing; changing the torch index never re-installed | Python `sha256` incl. index + GPU state |

## Second audit round (after the interface redesign)

Method: each suspicion was reproduced by running code before being listed; each fix has a regression test
(`tests/test_lora_mapping.py`, `tests/test_fixes.py`) and, for UI items, was re-checked in a real browser.

| ID | Sev | Finding (evidence) | Fix |
|---|---|---|---|
| R1 | S2 | Dropdown lists opened ~260 px too low, covering other cards. The panel fade-in animated `transform`, which becomes the reference for Gradio's `position:fixed` lists | Opacity-only animation; list now opens 10 px under its field (measured) and flips upward when there is no room |
| R2 | S2 | **SD1.5 LoRA decoder layers were silently skipped**: the hand-typed diffusers→original name table was off by one (6 of 33 modules unmatched; SDXL `down_blocks_2` missing, bogus `down_blocks_0`); conv layers (LoCon) never mapped | Mapping is generated from the real layouts and now includes resnets/samplers; unmatched modules produce a `⚠` line, a toast and a count in the final message. Test uses hand-listed real layer pairs and **fails on the old code** |
| R3 | S2 | Python 3.10 allowed, but current `diffusers` needs ≥3.11 → pip would silently pick an old diffusers | 3.11+ enforced in launcher, `webui.bat`, `webui.sh`, README |
| R4 | S2 | Generation had never run on a real diffusers pipeline | `webui.bat --doctor` runs one (tiny random weights, offline) through the app's code; also run here against diffusers 0.30.3 / transformers 4.44.2: scheduler switch, callbacks, preview, output all pass. **Still unverified: diffusers 0.43 / transformers 5.x** — the doctor will tell you on your machine |
| R5 | S2 | **Closed tab kept its model in memory** (Gradio holds state up to an hour) | `unload` event frees it (never while a job runs); `State(delete_callback=…)` as safety net. Browser test: 1 → 0 models within 1 s of closing the tab |
| R6 | S2 | **Gradio cache grew forever** in `%TEMP%` (every image stored twice) | Cache moved to `<data>/cache/gradio` (uploads now *move* on the same drive), `delete_cache=(30 min, 2 h)`, old leftovers purged at start |
| R7 | S2 | A hung download could never be cancelled and held the only job slot until restart | HF download/etag timeouts (30 s/15 s); second **Stop** press force-frees the lock (epoch counter makes the abandoned worker's late release harmless); header chip shows elapsed time and the hint |
| R8 | S3 | Header cache held full key lists (~0.3 MB/file, up to ~150 MB) | Caches a 4-value classification per file (<200 KB for 20 SDXL-size files) |
| R9 | S3 | Windows 260-char limit can break Hugging Face downloads | Detected (registry `LongPathsEnabled` + estimated path length): warning before loading and in `--doctor` |
| R10 | S3 | Status timer called `torch.cuda.mem_get_info()`/`get_device_name()`, which create a CUDA context (hundreds of MB VRAM) even if you only merge | GPU header uses `nvidia-smi` (no console window, 8 s cache) until CUDA is already initialised; test asserts torch.cuda is never touched |
| R11 | S3 | Merge pre-scan reads every input fully before starting (minutes on an HDD) | Optional (Advanced → “Scan the input files…”); the output is always scanned |
| R12 | S3 | CSS relies on Gradio internals; `<7` allowed untested minors | Pinned to the tested range 6.32–6.39, startup note and `--doctor` warning outside it |
| R13 | S3 | Toast covered the Load/Run buttons; Stop always visible; header chips re-rendered every tick | Toasts bottom-right; Stop shown only while a job runs (pure CSS); chips update only when changed and immediately when a job ends; single focus ring |

Self-inflicted and caught: while fixing backslashes in Windows path strings I briefly broke the
unrelated `safe_filename` splitter; the existing test suite failed immediately, it was restored and every
raw string was diffed against the pre-change file.

Verified clean (no action needed): all 8 merge methods match closed-form references exactly; no memory growth
over 155 repeated merges; a leftover hidden Model C is ignored by methods that don't use it; no
`trust_remote_code`; unsafe pickle loading stays opt-in.

## Launcher regression (reported: "the bat file isn't working")

| ID | Sev | Finding | Fix |
|---|---|---|---|
| L1 | S1 | **`webui.bat` had a syntax error and could not run at all.** My Python-3.11 wording edit put `(or 3.11)` inside an `if ... (` block; the unescaped `)` ended the block early. cmd.exe parses the whole block before running it, so the script died there even when Python was installed | Rewritten with **no multi-line blocks** (labels and `goto` only), every echoed path quoted (a folder like `C:\R&D` would break `echo`), no `for /f` quoting traps |
| L2 | S2 | Venv creation/health-check lived in batch, where nothing could be tested | Moved into `launcher.py` (`bootstrap_venv`): creates `./venv`, verifies it, re-launches itself inside it; clear message for a broken venv |
| L3 | S2 | Nothing would have caught L1 (cmd.exe is not available in the test environment) | `tests/test_bat.py`: lint (CRLF, ASCII, no blocks, no special characters in comments, labels exist, quoted paths) **plus an emulator of the batch subset that runs the control flow through 8 scenarios** (py found / only python / none found / bad PYTHON / missing files / launcher fails / success). The lint test **rejects the previously shipped file** |

Verified: lint + emulator pass; a real end-to-end run of `launcher.py` (system Python → creates venv →
re-runs inside it → doctor) works. **Not verified: an actual cmd.exe run** (the Wine package crashes in this
sandbox), so a first real launch on your PC is still the final test — if it fails, the message printed in a
Command Prompt window is exactly what I need.

## Interface redesign (`theme.py`, `ui_parts.py`, `app.py` layout)

The previous interface was broken, not just plain: boxes nested inside boxes with mismatched greys, a
"System" card eating the top of the page, six tabs, every control always visible, a slider used as a
progress bar, and a content column that did not use the screen. Rebuilt and checked in a real headless
browser (light, dark, 420 px phone width, and live runs):

| ID | Sev | Finding | Fix |
|---|---|---|---|
| U1 | S2 | Nested card chrome (Gradio blocks inside custom cards inside groups) | Token-based theme; blocks are transparent, one surface per card |
| U2 | S2 | Six tabs, all fields always visible; Model C / β / seed shown for methods that ignore them | 3 tabs; **method-aware controls**; advanced options in accordions |
| U3 | S2 | Progress shown with a `Slider`; errors dumped raw into a textbox | Animated progress bar + one-line caption; validation as toasts; full log in a collapsible panel |
| U4 | S2 | Model A and B both pre-selected to the first file (instant invalid merge) | A = first, B = second |
| U5 | S3 | Live preview in a separate box (blank space, latent-sized speck) | Preview is the last gallery tile, upscaled; finished images captioned with seed |
| U6 | S3 | Stop only existed per tab, hidden state | Header Stop + per-panel Stop, all via the global job lock |
| U7 | S3 | New merge outputs invisible until manual refresh | Dropdowns, library and status refresh automatically (on job end, tab switch, load) |
| U8 | S3 | Container shrank to its content on some tabs (`margin:auto` on a flex item) | Explicit `width:100%`; fixed header overlap on phones |
| U9 | S3 | Hidden-tab duplicates / harness pitfalls | n/a (test tooling only) |

Verified visually and behaviourally: Merge (3 modes), Generate (load → live preview → finished),
Library, light/dark, phone width; a real merge and a real (fake-pipeline) generation were driven by
clicking in the browser. Not verified: appearance on real Windows fonts/DPI scaling, and Safari/Firefox
(checked in Chromium only).

## Others

* `setup_workspace.py` (S2): workspace was relative to the *current directory*, so launching from anywhere else created a second empty workspace → now anchored to the file.
* `theme.py` (S3): blocking Google-Fonts `@import` on every load (stalls offline, third-party request) → opt-in `MODEL_BREEDER_WEBFONTS=1`, Segoe UI/Consolas fallbacks.
* `requirements.txt` (S2): `numpy` missing though used everywhere; `gradio` unbounded (v7 would break) → `numpy` added, `gradio>=6,<7`.
* `webui.sh`: unchanged (not in scope); still works with the new `app.py`.

## Verification — and its limits

**Run here (Linux, Python 3.12, torch 2.2.2, gradio 6.32): all automated tests passing (see README)** —
all 8 merge modes (valid files, finite values, preserved int64 tensors), exact weighted-sum
maths, LoRA/LoKr/LoHA maths against reference formulas, failed/cancelled re-runs preserving the
previous file, no leftover temp files, filename sanitiser, symlink-safe path check, job lock +
cancellation of an orphaned job, unsafe-pickle gating, hostile safetensors header, upload
semantics, launcher logic, and a live Gradio server driven through its HTTP API
(binds to loopback, real merge end-to-end), plus generation streaming against a fake pipeline.

**Not verified — please treat as untested until you run it:**
1. **`webui.bat` was never executed** — no Windows/`cmd.exe` here. It is deliberately minimal and
   the logic lives in the tested `launcher.py`, but its first run on your PC is the real test.
2. **The CUDA PyTorch index (`cu128`) could not be checked** from this sandbox. If the install step
   falls back or warns, set `TORCH_INDEX_URL` (see README) and run `webui.bat --reinstall`.
3. **Real diffusers pipelines** (SD1.5/SDXL single-file, Z-Image, Krea 2, Anima) were not run —
   no GPU and too little disk for diffusers/transformers. Loading, CPU-offload and bf16 paths
   are written defensively but are unexercised. Krea 2/Anima remain experimental upstream.
4. Newest torch (2.15 / CUDA 13) was installed but could not be used for tests (disk quota);
   tests ran on torch 2.2.2.
5. Performance on multi-GB files and Windows-specific file locking behaviour were reasoned
   about, not measured.

---

# Audit of the layer-rules update (goal → plan → analysis → critique → fixes)

**Goal.** Make the layer-merge update safe to ship: no silent data corruption, behaviour that matches what the UI
promises, no regressions. **Method.** Read every module; compile + pyflakes; ran the original 106 tests (all green);
then *executed* targeted probes against the new feature, and fixed only what a probe or test confirmed.

| # | Sev | Finding (reproduced) | Fix |
|---|-----|----------------------|-----|
| 1 | S1 | `nan`/`inf` accepted in block weights, ratios, LoRA strengths. A LoRA bake with one NaN block weight **zeroed the base layer** (NaN→0 sanitiser) and still passed the post-flight scan | `parse_bw`/`parse_ratio` reject non-finite; new `guards.require_finite` enforced in `merge_checkpoints`, `bake_lora_stage`, `blend_checkpoints` (via `sanity_check_block_weights`) before any file is opened |
| 2 | S2 | Layer rule `= 0` is documented as "keep Model A" but **Sum Twice / Triple Sum kept mixing in Model C** (β never scaled) | β scaled by the same multiplier for modes 4–5 only; DARE/XDARE β (a drop *rate*) deliberately untouched |
| 3 | S3 | A rule matching no tensor (typo / missing prefix) failed silently | `log_layer_rule_report`: per-rule match counts, `⚠` warning (surfaces as a toast) for zero matches; note that rules replace per-block ratios |
| 4 | S3 | Rule parser: no inline comments, unbounded rule count / pattern length | `#` comments, 500-rule and 300-char limits |
| 5 | S3 | Inspector showed `layer_rules_json` as raw JSON; untrusted file metadata rendered unescaped (remote-image / link injection, table breaks, unbounded length) | Rules shown as a table; `_md_text`/`_md_code` escape and cap all metadata |
| 6 | S3 | FP16 conversion and INT8→FP16 restore could overflow finite values to ±Inf | `_to_f16_clamped` (±65504; existing NaN left visible) |
| 7 | S3 | `webui.sh`: unquoted `COMMANDLINE_ARGS` (broke `--auth "a b"`, globbed `*`); broken venv gave a confusing failure; README's `--doctor/--test` only worked on Windows | `shlex` splitting with a clear error, broken-venv check, `--doctor`/`--test` |
| 8 | S4 | UI help text promised "targets" the LoRA rules can't deliver on their own; LoRA metadata always carried `layer_rules_json: []`; unused imports | Help text explains *set* semantics + how to target one part; metadata only when used; imports removed |

**Tests:** 106 → 125 (`tests/test_layer_rules.py`). 16 of the 19 new tests fail on the original code; the other 3 are
guards that pin behaviour that must not change. **UI:** driven in headless Chromium (add rule, expert editor, merge,
toast) with no console errors.

**Known limitation, documented not changed:** the 20-value block vector follows the SDXL layout, so SD1.5
`input/output_blocks.9–11` always get the normal strength; layer rules can address them (see README).
**Still unverified here:** `webui.bat` (no Windows), real diffusers pipelines, CUDA wheel index.

---

# Update: generator speed / memory modes
Added `Speed / memory` (Auto · Fastest · Low VRAM · Lowest VRAM) to Generate → Model. Logic lives in the pure,
unit-tested `engine.plan_memory_strategy`; `ImageGenSession.load(perf_mode=…)` applies it with a safe fallback chain
(sequential → model offload → plain GPU load). Previously the only memory behaviour was a single all-or-nothing
offload check and attention slicing on cards under 8 GB. Tests: 125 → 135. **Not measured:** real GPU speed/VRAM
numbers (no GPU here); `torch.compile` was deliberately not added (long first-run compile, fragile on Windows).


## Update: more block-weight presets + real-time resource monitor
| # | Finding | Change |
|---|---------|--------|
| 1 | Only 6 / 5 block-weight presets | 17 checkpoint / 15 LoRA presets built by one helper (`_bw_vec`), all validated by tests |
| 2 | Choosing "Custom" reset the typed weights to all 1s | Custom now leaves the text untouched |
| 3 | Header refreshed every 5 s and `nvidia-smi` was cached 8 s, so VRAM looked frozen | Timer 1 s, `nvidia-smi` cache 1 s, tick bypasses the queue so a long merge cannot delay it |
| 4 | No CPU or GPU load shown | CPU % (psutil, non-blocking) and GPU % (`nvidia-smi`, tolerant of `[N/A]`) chips |
Verified: 147 tests pass; headless Chromium saw the header change roughly once per second and all 17 presets in the UI.
Not verified: GPU % on a real NVIDIA machine (none in the sandbox; parsing is unit-tested).

## Update: dropdown list design
Gradio's default option list used ~36 px rows and no height cap, so the 17 presets ran off the screen. `theme.py` now styles
`ul.option-list`: ~28 px rows, 13 px text, list capped at min(340px, 52vh) with a thin scrollbar, rounded panel, accent tint on
the selected row. Checked in light and dark mode in headless Chromium; applies to every dropdown in the app.

## Update: Stop / Quit
| # | Finding | Change |
|---|---------|--------|
| 1 | Stop was hidden whenever idle, so users could not find it | Header Stop is always visible |
| 2 | A job stuck in a native call can only be abandoned; memory stays held | New **Quit app**: confirm dialog, cancel job, free GPU, `os._exit(0)` after 1 s so the reply is delivered |
| 3 | Quit is a denial-of-service lever on shared apps | Refused when exposed (listen/share/Colab) without `--auth`; `MODEL_BREEDER_ALLOW_QUIT=1` overrides; loopback is not trusted for shared links because tunnels arrive from 127.0.0.1 |
| 4 | Hover on the new red button turned it white-on-white | Explicit hover/active/focus colours (caught in a screenshot) |
Verified: unit tests (policy, handler, exit mocked) and a real-browser run where Cancel kept the process alive and OK ended it.

## Update: start-up splash, warm-up, generator preview scrollbar
| # | Finding | Change |
|---|---------|--------|
| 1 | First "Load checkpoint" paid ~4 s and ~275 MB to import diffusers | `warmup.py` imports it in a background thread after start (RAM-gated, never raises, header chip) |
| 2 | Half-built page visible while Gradio hydrates | `splash.py` overlay (compositor-only animations, removed from the DOM afterwards, 10 s hard cap, reduced-motion aware) |
| 3 | Preview box: Gradio forces `overflow-y: scroll` on a fixed 560 px box; one 1024 px image plus caption is 586 px, so a scrollbar appeared and cropped it | Height now follows content, scroll only when needed (capped to the window), 3 columns from 5 images so 8 fit |
| 4 | Warm-up state flickered to "idle" for an instant when the thread started (found by a new test) | Removed the reset; `run()` accepts "pending" |
Verified: 179 tests; headless Chromium measured 1/2/4 images with no scroller, 6/8 fit with 3 columns; splash timeline and the
warm-up chip observed live. Not verified: splash look on Firefox/Safari, real speed-up on a GPU machine (4 s import measured here).

## Update: merge-quality tools
| # | Addition | Notes / limits |
|---|----------|----------------|
| 1 | Preserve weight strength | Heuristic. Only 2-D+ tensors, only true interpolations (weights in [0,1] summing to 1), factor capped at 1.5 |
| 2 | TIES mode (mode 8) | A is the base; trim + sign election; works with or without C; layer rules apply to alpha, never to the trim fraction |
| 3 | Difference map + suggested block weights | Relative change and cosine per block; suggestion is a heuristic starting point |
| 4 | Health report | Flags blocks < 85% / > 125% of the parents' strength (bad: < 60% / > 160%) and zeroed tensors; informational, no auto-repair |
| 5 | SDXL FP16 VAE warning | Architecture heuristic, not a weight test |
| 6 | Recipe reuse | Metadata is untrusted: every field validated; alpha is now recorded (older files lack it) |
| 7 | Same-seed compare | One model at a time; a failing model does not stop the others; unloads the current model |
Also fixed while testing: the new Quit button/Markdown tables clashed with the theme (rows carried a default border).
Verified: 220 tests; headless Chromium ran analyse -> apply weights -> TIES controls -> merge with health report -> recipe load -> compare prefill.
Not verified: real image generation in Compare (no GPU/diffusers pipelines here; tested with a fake session), quality gains on real models.

## Round: VAE listing + user presets

- **Bug (VAE selectors empty):** a file counted as a VAE only if *every* tensor name had a VAE prefix (or "vae" was in the file name), and only `.safetensors` was scanned. Real VAEs often carry a few stray keys (`loss.*`, `model_ema.*`), use unusual names (e.g. `kl-f8-anime2`), or are `.pt`/`.ckpt`. They vanished from both VAE dropdowns (and could show up as checkpoints).
- **Fix:** VAE detection now needs ≥90 % VAE tensors plus at least one encoder/decoder tensor; the VAE folder lists every `.safetensors/.ckpt/.pt/.pth` that is not clearly a LoRA, full checkpoint or quantized archive; stray training keys are skipped when baking. Tests: `tests/test_vae_listing.py`.
- **Presets:** 9 new block-weight presets (Anatomy Focus, Face & Skin, Ultimate Detail & Anatomy, 6 Illustrious recipes) copied from the supplied screenshots; the five that matched existing presets were not duplicated. Every checkpoint preset now has a one-line description under the dropdown. Tests: `tests/test_user_presets.py`.

## Round: dropdown width + Settings tab

- **Bug:** Gradio gives the dropdown popup `min-width: fit-content`, so a long preset name made the popup wider than its field. The popup is now pinned to the field width and long names wrap (`theme.py`).
- **Settings tab** (`settings.py`): cosmetic only, applied by a head script (no theme flash, instant, no reload); only whitelisted values are accepted both in the browser and on the server, and a custom colour must be `#RRGGBB`, so nothing typed reaches CSS/HTML. Header chips carry `data-chip` keys so they are hidden by CSS. Tests: `tests/test_settings.py`.

## Round: LoRA quality tools

- The per-module LoRA/LoKr/LoHA maths now lives in one function (`lora_module_delta`) used by the baker and every analysis; a golden test confirmed baked files stayed byte-identical.
- Predicted change matches the measured change of a real bake (tested). Thresholds are heuristics.
- Negative LoRA weights flip clash detection (opposing LoRAs reinforce when one is negative).
- Fixed: the bake log named the temp file instead of the final one.
- Not verified: real SDXL-size LoRAs (timing), real generation in "Preview strengths" (tested with a fake generator).

## Round: dropdown highlight + empty popup
- Selected-option highlight was clipped on the right: `.item` overflowed the list's padding box. Fixed with `box-sizing: border-box; width: auto; max-width: 100%` (measured 5 px gap on both sides).
- Empty dropdowns (e.g. recipe "Merged file") left a thin bordered sliver: lists with no `<li>`, and their wrapper, are now `display: none`.

## Round: more quantization modes
- Added BF16, FP8 E4M3/E5M2, scaled FP8, NVFP4 and INT4 via one streaming `quantize_checkpoint`; a single `restore_quantized` handles all archives (INT8 v1 unchanged).
- Writer fix: 0-d tensors (scalar scales) could not be byte-viewed; `_stream_safetensors` now reshapes to 1-D first.
- Safety rules: 1-D, tiny, integer, sensitive (norm/embedding/first-last/VAE) and block-misaligned tensors stay 16-bit; archive inputs and reserved key names are rejected; cancel removes the partial file.
- Not verified: loading outputs in real ComfyUI/Forge or on Blackwell GPUs; ComfyUI layout follows my understanding of its convention; NVFP4 scales are row-major, not swizzled.

## Round: full audit
See AUDIT.md — header validation and truncation detection, bounded header reads, NaN-safe blend, friendly file errors with the workspace path scrubbed, merge fallback reporting, failed-load release, Colab login notice.

## Round: app lock
See docs/APP_LOCK_DESIGN.md (plan, design, section 8 changes found while building, section 9 critique). Server-side ASGI gate, scrypt-hashed secret, rate-limited, fail-closed on a damaged file. Found and fixed during browser testing: save path that never reached the server while the lock was off, double-mounted pad that swallowed drags, radio snapping back after a failed save.

## Round: small animations
CSS-only (theme.py, 'Small motion' block): no layout properties animated, every duration <= 0.3 s, appear-animations only (nothing is hidden waiting for an animation to end), disabled by the in-app Reduce animations switch and prefers-reduced-motion. Verified in a browser: tab panel, selected tab, accordion body, press-in transform, and reduced-motion override; no page errors.

## Round: layout fixes
- Activity log could not be scrolled while a job ran: the Generate preview column is position:sticky and was taller than the window, so its lower part (the log) was unreachable, and Gradio's autoscroll pulled the log back down on every update. A small script now un-sticks any sticky column taller than the window and the logs follow new output only while you are at the bottom.
- Header: shorter GPU name, smaller chips, uniform 34 px buttons, chips take the remaining width.
- Preview gallery: scrollbar hidden (wheel/touch still scroll), a little more room.

## Round: languages, About, dialogs, library delete
- Language: DOM text translation in the browser from `i18n_data.txt` (314 texts x 10 languages, written by me, not professionally reviewed). Coverage is partial by design: logs, errors, server notices, file/model names and long help paragraphs stay English, so some screens mix languages. ~190 KB is inlined in every page. No right-to-left language yet.
- Right-click block is only a deterrent (also removes right-click paste; dev tools and keyboard still work).
- Quit and delete confirmations are an in-app modal (focus trap, Esc, Cancel focused for destructive actions). Library delete is restricted to direct, non-link files in the workspace folders, refuses during a job, and reports per-file failures (Windows may refuse a file in use).
- Found while testing: old quit test asserted the browser confirm() text; duplicate 'Appearance' key in the translation table. Verified in a browser: switching es/ja/hi/ru/de and back to English, persistence after reload, dialogs translated, no page errors.
- Number boxes beside sliders (reported from a screenshot): clearing the box and leaving it silently set the weight to 0, and typed values outside the range (e.g. -3.7) or off the step (0.333) were sent as-is. A small script now restores the last good value if the box is left blank, clamps to min/max and rounds to the step. Verified in a browser.
- Update check: manual only (no background call), read-only, certificate verification on, result cached 10 min, links limited to github.com. Cannot auto-install (replacing running files is risky); it points to the release zip. Not verified against live GitHub from the build sandbox (its proxy answers 403); logic is covered by unit tests with a fake GitHub and a browser test with mocked responses. A 403 from GitHub is reported as rate limiting.
- Accent colour: root cause was Gradio re-scoping the theme CSS under `.gradio-container-X .contain`, which re-declared every `--mb-*` token below the container; the settings override now targets html/body/container/.contain with !important and also remaps Gradio's `--primary-*` scale. Checked with a computed-style scan (Rose/Emerald/Amber, light and dark, all tabs, dialogs): no indigo left except the Custom-colour swatch, which shows its own value.
- In-app updater: tested with a real local HTTP server and real zips (happy path, libraries step, failed pip, zip-slip, links, corrupt/damaged zip, broken Python, mid-install failure with rollback, cancel, restart) and end to end in a browser against a fake GitHub (live progress, restart, page reload, new version, user data untouched). NOT verified against live GitHub or on Windows; the Windows restart opens a new console window via CREATE_NEW_CONSOLE. Files removed in a newer release are not deleted. If a release changes requirements.txt the pip step needs internet access.
