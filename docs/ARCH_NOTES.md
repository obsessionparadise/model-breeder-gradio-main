# Architecture notes — Krea 2, Z-Image, Anima (v2.6)

Why these notes exist: v2.6 adds real **checkpoint merging** and **LoRA baking** for Krea 2, Z-Image and Anima.
Nothing here was guessed. Every name table was checked against the model classes and converters of
`diffusers 0.43` (`Krea2Transformer2DModel`, `ZImageTransformer2DModel`, `CosmosTransformer3DModel` + `AnimaTextConditioner`,
and `diffusers.loaders.single_file_utils.convert_*_checkpoint_to_diffusers`,
`diffusers.loaders.lora_conversion_utils._convert_non_diffusers_*_lora_to_diffusers`).

## What was researched

| Model | Facts used |
|---|---|
| **Krea 2** | Single-stream DiT (~12.9B), SwiGLU MLP, grouped-query attention, Qwen3-VL-4B text encoder, Qwen-Image VAE. Turbo: 8 steps, CFG 0, shift 1.15. Raw: 52 steps, CFG 3.5. Community LoRAs are trained on Raw and applied to Turbo. Flux Krea LoRAs do not fit. |
| **Z-Image** | Single-stream DiT. Original / ComfyUI files use fused `attention.qkv`; the diffusers layout splits it into `to_q/to_k/to_v`. |
| **Anima** | Cosmos-Predict2-2B derivative: 28 blocks, an `llm_adapter` (diffusers: `text_conditioner`), Qwen3-0.6B text encoder, Qwen-Image VAE. Variants: Base, Aesthetic, Turbo. |

## Key layouts handled (see `core/dit.py`)

* **Krea 2 original:** `blocks.N.attn.{wq,wk,wv,wo,gate}`, `blocks.N.mlp.{gate,up,down}`, `txtfusion.*`, `first`, `last.*`.
  **Diffusers:** `transformer_blocks.N.attn.to_q…`, `ff.*`, `text_fusion.*`, `img_in`, `final_layer.*`.
* **Z-Image original:** `layers.N.attention.{qkv,out}`, `feed_forward.w1/w2/w3`, `x_pad_token`, `cap_pad_token`.
  **Diffusers:** `to_q/to_k/to_v`, `to_out.0`, `all_x_embedder`, `all_final_layer`.
* **Anima original:** `blocks.N.{self_attn,cross_attn}.*`, `mlp.layer1/2`, `adaln_modulation_*`, `llm_adapter.*`.
  **Diffusers:** `transformer_blocks.N.attn1/attn2`, `text_conditioner.*`.
* Key prefixes `model.diffusion_model.`, `diffusion_model.` and `net.` are stripped generically.
* LoRA styles: ComfyUI/ai-toolkit `diffusion_model.*` / `base_model.model.*`, kohya `lora_unet_*`, PEFT `lora_A/lora_B`
  (also `.default`), dotted `.lora.down/.up`, diffusers `transformer.*`, and fused-`qkv` LoRAs (applied row-wise).

## Design decisions

1. **Merge in the checkpoint's own key space.** The output keeps the naming of the input files, so it loads wherever
   the inputs loaded. Both inputs must be the same model *and* the same layout.
2. **20 block slots, same as SD/SDXL**, so recipes, presets and the weight editor keep working:
   slot 0 `IN` = input side (embedders, text fusion, refiners, Anima LLM adapter); slots 1–18 `B01…B18` = the main blocks in
   18 equal groups; slot 19 `OUT` = final layer.
3. **BF16 output by default** (native precision). F16/F32 are not offered for these models: FP16 overflows more easily on large DiTs.
4. **Refuse rather than guess:** fp8 / scaled-fp8 files (`*_fp8_scaled`), mixed model types, mixed layouts, a LoRA that matches
   nothing (an error, never a silent no-op), VAE baking and Final blend (not applicable).
5. DoRA layers are skipped with a warning; text-encoder LoRA layers are ignored (the text encoder is a separate file).
6. A Turbo/distilled advisory is logged when the file name or metadata says turbo / distill / lightning / schnell.

## How it was tested

`core/tests/_dit_fixtures.py` builds **tiny but real** models from the installed diffusers classes, writes them in the
original layout through an inverse mapping that is itself validated by the official converters (strict `load_state_dict`),
then tests: detection, merge correctness for every method, bake correctness for every LoRA style (exact delta), fused qkv,
block weights, layer rules, refusals, `analyze_loras`, difference analysis, health report, bake check. About 70 tests.

## Limits (honest)

* **Not run on real 12.9B weights** (no network or GPU here). The key tables follow the code that loads those weights,
  and the tiny models share their structure, but a real file may carry something unforeseen: please report it with the Activity log.
* The real Anima file prefix is assumed to be `net.` / none / `diffusion_model.`; all three are handled.
* Single `.safetensors` files only. A sharded diffusers folder must first be consolidated into one file.
* Generating (v3.1) reads three local files; see the next section.
* Strength guidance: LoRAs trained on Krea 2 Raw behave strongly on Turbo. Start at about 0.3–0.5 each and check "touched weights moved by X %".

## Generating from local files (v3.1, `core/local_parts.py`)

* No configs are needed: layer counts and widths are read from the tensor shapes of each file. Settings no shape shows
  (rope base, flow shift, Krea 2's dynamic shifting, Anima's rope scale) are written in the code, taken from the
  `diffusers` library and ComfyUI's model definitions.
* Text encoders: Qwen3-4B (Z-Image), Qwen3-VL-4B (Krea 2), Qwen3-0.6B base (Anima). VAEs: Flux layout (Z-Image),
  Wan / Qwen-Image layout (Krea 2, Anima). Tokenizers are bundled.
* Anima runs through `core/anima_pipeline.py`, the steps of diffusers' modular Anima pipeline written as one pipeline.
* Tested with tiny models of the same structure, saved in the single-file layouts, with the network blocked: every
  loaded weight is compared with the source. **Not tested with the real full-size files.**
