# Full audit — findings, goals and fix plan

Method: static checks (pyflakes, compile, pattern scans for pickle/eval/shell/HTML interpolation), manual review of
engine / guards / app / launchers, and dynamic tests: 11 malformed-safetensors cases x 8 operations, 288 merge combinations
(f32/bf16/f16/fp8 x all 9 modes x fp16/fp32 output), 8 hostile dropdown values x 7 handlers, 109 hostile parser / recipe /
settings inputs, 11 odd LoRAs x 4 operations, empty-state click sweep of every tab, phone/tablet layout sweep (light+dark).

## Goals
1. No handler shows a raw traceback or an absolute path for an expected problem (missing, stale, truncated or corrupt file).
2. Corrupt or truncated inputs are rejected up front with a clear message, never half-way through a long job.
3. No input can make a job fail late (after minutes of work) for a reason that could be checked or sanitised earlier.
4. Silent behaviour changes (tensors skipped or falling back to another formula) are reported in the log.
5. No resource is left held after a failed model load.

## Findings (all verified by running code) and status
| # | Sev | Finding | Fix |
|---|---|---|---|
| F1 | M | Header entries were never validated; a corrupt-but-parseable header (bad shape/offsets/metadata types, truncated data) surfaced as raw `SafetensorError` deep inside converters | `guards.read_safetensors_header` validates entries and detects truncated files |
| F2 | M | `blend_checkpoints`, `bake_lora_stage`, `bake_vae` read the header by hand: no size bound (a hostile length asked for an EB read) and no validation | all use the bounded, validated `sf_header` |
| F3 | M | Final blend copy paths did not sanitise NaN/Inf, so a NaN in an input failed the job at post-flight, minutes later | NaN/Inf sanitised like the merge path |
| F4 | M | Missing/stale file in a dropdown gave a full traceback with absolute workspace paths (VAE bake, LoRA analyse/preview, metadata reader) | friendly short errors; workspace path scrubbed from every message and log |
| F5 | L | `SafetensorError`, `JSONDecodeError`, `struct.error` were shown as tracebacks | mapped to a clear "not a valid / complete safetensors file" message |
| F6 | L | `int(float('inf'))` on the DARE seed raised OverflowError | safe integer parsing |
| F7 | L | An unknown merge-method label raised KeyError | clear message |
| F8 | L | A failed model load left the half-built pipeline referenced until the traceback was dropped | pipeline released and GPU cache emptied on any load failure |
| F9 | L | Colab share link has no login and no warning | one-time notice recommending `--auth` |
| F10 | L | Merge silently copied tensors whose shapes/types differ between A and B (e.g. inpainting vs normal) and silently fell back to a weighted sum for tensors missing from C | counted and reported in the log with examples |
| F11 | L | stray quote in a webui.sh error message | fixed |

Checked and found sound (no change needed): merge maths across dtypes and modes, atomic writes and cancel clean-up, job lock and
force-release epochs, path safety (`safe_child`, `safe_filename`), pickle policy, quantizer streaming, LoRA tools on malformed
LoRAs, parsers (no ReDoS), settings sanitiser, HTML escaping in builders, layout at 360-768 px, empty-state behaviour of every button.

## Not verifiable here
Windows batch launcher behaviour, real GPU generation/offload paths, real SDXL-size timings, Colab runtime, Blackwell hardware.
