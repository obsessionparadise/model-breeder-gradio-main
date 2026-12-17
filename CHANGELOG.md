# Changelog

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
