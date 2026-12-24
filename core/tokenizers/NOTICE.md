# Bundled tokenizers

A model weight file never contains its tokenizer, so these are shipped with the app and Z-Image / Krea 2 / Anima can
run without any download. They are data files, not code, and are unchanged copies.

| Folder | Tokenizer | Used by | Original publisher and licence |
|---|---|---|---|
| `qwen/` | Qwen2 / Qwen3 byte-pair tokenizer | Z-Image, Krea 2, Anima | Alibaba Qwen team, Apache License 2.0 |
| `t5/` | T5 sentencepiece tokenizer | Anima | Google, Apache License 2.0 |

Copies taken from the `comfy/text_encoders` folder of the ComfyUI repository (https://github.com/comfyanonymous/ComfyUI).
Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
