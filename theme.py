"""
Model Breeder — visual design system
=====================================
A calm, neutral "studio" look: one indigo accent, soft layered surfaces, generous
spacing, smooth 150-200 ms transitions, and a properly designed dark mode.

How it works
  * Design tokens are plain CSS variables (--mb-*), defined once for light and once
    for dark (Gradio toggles a `.dark` class on <body>).
  * Gradio's own variables (--body-background-fill, --input-background-fill, …) are
    re-pointed at those tokens, so every built-in component follows the palette.
  * Layout is done with our own classes (`mb-*`) set through `elem_classes`.

No web fonts are requested by default (nothing leaves the machine, and the page
renders instantly offline): the stack prefers Inter if installed, then Segoe UI
Variable / Segoe UI on Windows. Set MODEL_BREEDER_WEBFONTS=1 to load Inter.
"""
from __future__ import annotations

import os

import gradio as gr

_WEBFONTS = os.environ.get('MODEL_BREEDER_WEBFONTS', '').strip().lower() in ('1', 'true', 'yes')
_FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');"
    if _WEBFONTS else ''
)

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    text_size=gr.themes.sizes.text_md,
    font=(gr.themes.GoogleFont('Inter') if _WEBFONTS else 'Inter', 'Segoe UI Variable Text', 'Segoe UI',
          'ui-sans-serif', 'system-ui', 'sans-serif'),
    font_mono=('Cascadia Code', 'Consolas', 'ui-monospace', 'SFMono-Regular', 'monospace'),
)

CSS = _FONT_IMPORT + """
/* ═══ Tokens ═══════════════════════════════════════════════════════════ */
:root, .gradio-container {
  --mb-bg: #F4F5F8;
  --mb-surface: #FFFFFF;
  --mb-surface-2: #F3F4F8;
  --mb-surface-3: #E9EBF1;
  --mb-border: #E3E6EE;
  --mb-border-strong: #CDD2DE;
  --mb-text: #0F1424;
  --mb-text-2: #4A5268;
  --mb-text-3: #8A92A6;
  --mb-accent: #4F46E5;
  --mb-accent-2: #6D5DF6;
  --mb-accent-hover: #4338CA;
  --mb-accent-soft: #ECEBFD;
  --mb-accent-text: #3B33B8;
  --mb-ok: #12A150;       --mb-ok-soft: #E7F7EE;     --mb-ok-text: #0B6B36;
  --mb-warn: #D98A0B;     --mb-warn-soft: #FDF3DD;   --mb-warn-text: #8A5800;
  --mb-bad: #E5484D;      --mb-bad-soft: #FDECEC;    --mb-bad-text: #A8242A;
  --mb-shadow-sm: 0 1px 2px rgba(15,20,36,.05);
  --mb-shadow: 0 1px 2px rgba(15,20,36,.04), 0 4px 14px -4px rgba(15,20,36,.07);
  --mb-shadow-lg: 0 18px 40px -12px rgba(15,20,36,.18);
  --mb-header-bg: rgba(244,245,248,.82);
  --mb-ease: cubic-bezier(.22,.61,.36,1);
  --mb-radius: 16px;
  --mb-radius-sm: 11px;
}
.dark, .dark .gradio-container {
  --mb-bg: #0B0D13;
  --mb-surface: #12151D;
  --mb-surface-2: #181C26;
  --mb-surface-3: #212633;
  --mb-border: #232837;
  --mb-border-strong: #343B4F;
  --mb-text: #EEF0F6;
  --mb-text-2: #A3ACC2;
  --mb-text-3: #6B7389;
  --mb-accent: #6366F1;
  --mb-accent-2: #8B7BFF;
  --mb-accent-hover: #7478F5;
  --mb-accent-soft: rgba(99,102,241,.16);
  --mb-accent-text: #B4B9FF;
  --mb-ok: #2BC275;       --mb-ok-soft: rgba(43,194,117,.14);   --mb-ok-text: #73E3A8;
  --mb-warn: #F0A92B;     --mb-warn-soft: rgba(240,169,43,.14); --mb-warn-text: #F6C968;
  --mb-bad: #F26468;      --mb-bad-soft: rgba(242,100,104,.14); --mb-bad-text: #FF9EA1;
  --mb-shadow-sm: 0 1px 2px rgba(0,0,0,.4);
  --mb-shadow: 0 1px 2px rgba(0,0,0,.35), 0 6px 18px -6px rgba(0,0,0,.5);
  --mb-shadow-lg: 0 22px 48px -12px rgba(0,0,0,.65);
  --mb-header-bg: rgba(11,13,19,.78);
}

/* ═══ Re-point Gradio's variables at the tokens ══════════════════════════ */
.gradio-container, .dark .gradio-container, body, .dark {
  --body-background-fill: var(--mb-bg);
  --background-fill-primary: var(--mb-surface);
  --background-fill-secondary: var(--mb-surface-2);
  --body-text-color: var(--mb-text);
  --body-text-color-subdued: var(--mb-text-3);
  --block-background-fill: transparent;
  --block-border-width: 0px;
  --block-border-color: transparent;
  --block-shadow: none;
  --block-padding: 0px;
  --block-radius: var(--mb-radius-sm);
  --block-label-background-fill: transparent;
  --block-label-text-color: var(--mb-text-2);
  --block-label-border-width: 0px;
  --block-title-text-color: var(--mb-text-2);
  --block-title-text-size: 12.5px;
  --block-title-text-weight: 600;
  --block-info-text-color: var(--mb-text-3);
  --block-info-text-size: 12px;
  --border-color-primary: var(--mb-border);
  --border-color-accent: var(--mb-accent);
  --color-accent: var(--mb-accent);
  --color-accent-soft: var(--mb-accent-soft);
  --panel-background-fill: var(--mb-surface-2);
  --input-background-fill: var(--mb-surface-2);
  --input-background-fill-hover: var(--mb-surface-3);
  --input-background-fill-focus: var(--mb-surface);
  --input-border-width: 1px;
  --input-border-color: var(--mb-border);
  --input-border-color-hover: var(--mb-border-strong);
  --input-border-color-focus: var(--mb-accent);
  --input-radius: 10px;
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 3px var(--mb-accent-soft);
  --input-placeholder-color: var(--mb-text-3);
  --input-text-size: 14px;
  --button-primary-background-fill: var(--mb-accent);
  --button-primary-background-fill-hover: var(--mb-accent-hover);
  --button-primary-text-color: #fff;
  --button-primary-border-color: transparent;
  --button-secondary-background-fill: var(--mb-surface);
  --button-secondary-background-fill-hover: var(--mb-surface-2);
  --button-secondary-text-color: var(--mb-text);
  --button-secondary-border-color: var(--mb-border-strong);
  --button-large-radius: 12px;
  --button-small-radius: 10px;
  --button-large-padding: 12px 20px;
  --checkbox-background-color: var(--mb-surface-2);
  --checkbox-background-color-selected: var(--mb-accent);
  --checkbox-border-color: var(--mb-border-strong);
  --checkbox-border-color-selected: var(--mb-accent);
  --checkbox-label-background-fill: transparent;
  --checkbox-label-background-fill-hover: transparent;
  --checkbox-label-background-fill-selected: transparent;
  --checkbox-label-border-width: 0px;
  --checkbox-label-text-color: var(--mb-text);
  --checkbox-label-text-color-selected: var(--mb-text);
  --slider-color: var(--mb-accent);
  --table-border-color: var(--mb-border);
  --shadow-drop: var(--mb-shadow-sm);
  --shadow-drop-lg: var(--mb-shadow);
  --layout-gap: 16px;
  --loader-color: var(--mb-accent);
  --link-text-color: var(--mb-accent);
  --link-text-color-hover: var(--mb-accent-hover);
  --link-text-color-active: var(--mb-accent-hover);
  --link-text-color-visited: var(--mb-accent);
  --stat-background-fill: var(--mb-accent);
}

/* ═══ Page frame ═════════════════════════════════════════════════════════ */
html, body { background: var(--mb-bg) !important; }
body { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; letter-spacing: -0.005em; }
.gradio-container {
  width: 100% !important; max-width: 1280px !important; margin: 0 auto !important; box-sizing: border-box;
  padding: 0 24px 56px !important; background: transparent !important; color: var(--mb-text);
}
main.contain, .contain { padding: 0 !important; max-width: none !important; }
footer { display: none !important; }
* { scrollbar-width: thin; scrollbar-color: var(--mb-border-strong) transparent; }
::selection { background: var(--mb-accent-soft); color: var(--mb-accent-text); }

/* Neutralise Gradio's own grouped-form chrome — our cards provide the surface */
.form { background: transparent !important; border: none !important; box-shadow: none !important;
        gap: 14px !important; overflow: visible !important; }
.form > .block, .form > div { box-shadow: none !important; border-radius: 0 !important; }
.block { box-shadow: none; }
label > span, .block > label > span, span[data-testid="block-info"] { font-weight: 600; letter-spacing: 0; }

/* ═══ Header ═════════════════════════════════════════════════════════════ */
.mb-header { position: sticky; top: 0; z-index: 60; align-items: center !important; flex-wrap: nowrap !important;
  gap: 14px !important; padding: 14px 8px !important; margin: 0 -8px 8px !important;
  background: var(--mb-header-bg); backdrop-filter: saturate(1.4) blur(14px); -webkit-backdrop-filter: saturate(1.4) blur(14px);
  border-bottom: 1px solid var(--mb-border); }
.mb-header > .block, .mb-header > div { background: none !important; border: none !important; padding: 0 !important;
  min-width: 0 !important; box-shadow: none !important; }
.mb-brand { display: flex; align-items: center; gap: 12px; }
.mb-logo { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(135deg, var(--mb-accent-2), var(--mb-accent)); box-shadow: 0 4px 12px -2px color-mix(in srgb, var(--mb-accent) 45%, transparent); }
.mb-brand-name { font-size: 16px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; color: var(--mb-text); }
.mb-brand-sub { font-size: 12px; color: var(--mb-text-3); line-height: 1.3; }
.mb-chips { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
.mb-header > :nth-child(2) { flex: 1 1 0 !important; min-width: 0 !important; }
.mb-header > button { flex: 0 0 auto !important; height: 34px !important; min-height: 34px !important; padding: 0 14px !important;
  font-size: 13px !important; min-width: 0 !important; width: auto !important; }
.mb-chip { display: inline-flex; align-items: center; gap: 7px; padding: 4px 10px; border-radius: 999px; font-size: 11.5px;
  font-weight: 500; color: var(--mb-text-2); background: var(--mb-surface); border: 1px solid var(--mb-border);
  white-space: nowrap; }
.mb-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--mb-text-3); display: inline-block; flex: none; }
.mb-dot-ok { background: var(--mb-ok); box-shadow: 0 0 0 3px var(--mb-ok-soft); }
.mb-dot-warn { background: var(--mb-warn); box-shadow: 0 0 0 3px var(--mb-warn-soft); }
.mb-dot-error { background: var(--mb-bad); box-shadow: 0 0 0 3px var(--mb-bad-soft); }
.mb-dot-busy { background: var(--mb-accent); animation: mbPulse 1.3s ease-in-out infinite; }
@keyframes mbPulse { 0%,100% { box-shadow: 0 0 0 0 var(--mb-accent-soft); opacity: 1; } 50% { box-shadow: 0 0 0 6px transparent; opacity: .6; } }

/* ═══ Tabs ═══════════════════════════════════════════════════════════════ */
.tab-wrapper { border: none !important; padding: 0 !important; margin: 10px 0 6px !important; height: auto !important; }
.tab-container { gap: 4px; padding: 4px !important; background: var(--mb-surface-2); border: 1px solid var(--mb-border);
  border-radius: 13px; display: inline-flex !important; height: auto !important; width: auto !important; }
.tab-container::after { display: none !important; }
.tab-container button { border: none !important; background: transparent !important; color: var(--mb-text-2) !important;
  padding: 8px 20px !important; border-radius: 10px !important; font-weight: 600 !important; font-size: 14px !important;
  height: auto !important; transition: color .18s var(--mb-ease), background .18s var(--mb-ease), box-shadow .18s var(--mb-ease); }
.tab-container button:hover { color: var(--mb-text) !important; }
.tab-container button.selected { color: var(--mb-text) !important; background: var(--mb-surface) !important;
  box-shadow: var(--mb-shadow-sm), 0 0 0 1px var(--mb-border) !important; }
.tab-container button.selected::after { display: none !important; }
.tabitem { padding: 14px 0 0 !important; border: none !important; background: transparent !important;
  animation: mbRise .26s var(--mb-ease); }
.mb-panel { animation: mbRise .26s var(--mb-ease); }
/* opacity ONLY: an animated transform/filter on an ancestor becomes the containing block of Gradio's
   position:fixed dropdown lists and displaces them (verified: list opened ~280px too low). */
@keyframes mbFade { from { opacity: 0; } to { opacity: 1; } }

/* ═══ Cards ══════════════════════════════════════════════════════════════ */
.mb-card { background: var(--mb-surface) !important; border: 1px solid var(--mb-border) !important;
  border-radius: var(--mb-radius) !important; padding: 20px !important; box-shadow: var(--mb-shadow) !important;
  display: flex; flex-direction: column; gap: 14px !important; min-width: 0; }
.mb-card > .block, .mb-card > div { min-width: 0; }
.mb-card-head { margin-bottom: 2px; }
.mb-card-title { font-size: 15px; font-weight: 650; letter-spacing: -0.015em; color: var(--mb-text); }
.mb-card-sub { font-size: 12.5px; color: var(--mb-text-3); margin-top: 2px; line-height: 1.45; }
.mb-sticky { position: sticky; top: 84px; align-self: flex-start; }
.mb-sticky.mb-unstick { position: static; }   /* set by script when the column is taller than the window */
.mb-help { font-size: 13px; line-height: 1.5; color: var(--mb-text-2); background: var(--mb-surface-2);
  border-radius: 10px; padding: 10px 12px; border: 1px solid var(--mb-border); }
.mb-help b { color: var(--mb-text); font-weight: 600; }
.mb-muted { font-size: 12.5px; color: var(--mb-text-3); line-height: 1.5; }
.mb-notice { padding: 12px 14px; border-radius: 12px; font-size: 13.5px; line-height: 1.5; }
.mb-notice-info { background: var(--mb-accent-soft); color: var(--mb-accent-text); }
.mb-notice-warn { background: var(--mb-warn-soft); color: var(--mb-warn-text); }
.mb-notice-ok { background: var(--mb-ok-soft); color: var(--mb-ok-text); }
.mb-notice-bad { background: var(--mb-bad-soft); color: var(--mb-bad-text); }
.mb-notice code, .mb-help code { font-family: var(--font-mono); font-size: 12px; padding: 1px 6px; border-radius: 6px;
  background: rgba(127,127,160,.16); }

/* ═══ Controls ═══════════════════════════════════════════════════════════ */
input, textarea, select, .wrap-inner, .secondary-wrap { transition: border-color .16s var(--mb-ease), box-shadow .16s var(--mb-ease), background .16s var(--mb-ease) !important; }
input[type="text"], input[type="number"], textarea, .wrap-inner { font-size: 14px !important; }
textarea { line-height: 1.55 !important; }
button { transition: transform .15s var(--mb-ease), box-shadow .2s var(--mb-ease), background .18s var(--mb-ease),
  border-color .18s var(--mb-ease), opacity .18s var(--mb-ease) !important; }
button.primary { background: linear-gradient(180deg, var(--mb-accent-2), var(--mb-accent)) !important; color: #fff !important;
  border: none !important; font-weight: 650 !important; font-size: 14.5px !important; height: 46px; letter-spacing: -0.005em;
  box-shadow: 0 1px 0 rgba(255,255,255,.18) inset, 0 6px 16px -6px color-mix(in srgb, var(--mb-accent) 60%, transparent) !important; }
button.primary:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.06);
  box-shadow: 0 1px 0 rgba(255,255,255,.22) inset, 0 10px 22px -8px color-mix(in srgb, var(--mb-accent) 70%, transparent) !important; }
button.primary:active:not(:disabled) { transform: translateY(0) scale(.985); }
button.primary:disabled { opacity: .5; box-shadow: none !important; cursor: not-allowed; filter: saturate(.6); }
button.secondary { background: var(--mb-surface) !important; border: 1px solid var(--mb-border-strong) !important;
  color: var(--mb-text) !important; font-weight: 600 !important; box-shadow: var(--mb-shadow-sm) !important; }
button.secondary:hover:not(:disabled) { background: var(--mb-surface-2) !important; transform: translateY(-1px); }
button.secondary:active:not(:disabled) { transform: scale(.985); }
button.secondary:disabled { opacity: .5; cursor: not-allowed; }
button.mb-ghost { background: transparent !important; border: 1px solid transparent !important; box-shadow: none !important;
  color: var(--mb-text-2) !important; font-weight: 600 !important; }
button.mb-ghost:hover:not(:disabled) { background: var(--mb-surface-3) !important; color: var(--mb-text) !important; transform: none; }
button.mb-stop { color: var(--mb-bad-text) !important; border: 1px solid transparent !important; background: transparent !important;
  box-shadow: none !important; height: 34px; font-size: 13px !important; }
button.mb-stop:hover:not(:disabled) { background: var(--mb-bad-soft) !important; transform: none !important; }
.mb-header button.mb-stop { border-color: var(--mb-border) !important; background: var(--mb-surface) !important; }
button.mb-stop { display: none !important; }
.mb-header button.mb-stop { display: inline-flex !important; }   /* the header Stop is always reachable */
button.mb-quit { height: 34px; font-size: 13px !important; font-weight: 650 !important; color: #fff !important;
  background: var(--mb-bad) !important; border: 1px solid transparent !important; box-shadow: none !important; }
button.mb-quit:hover:not(:disabled), button.mb-quit:active:not(:disabled), button.mb-quit:focus-visible {
  background: var(--mb-bad) !important; color: #fff !important; filter: brightness(1.12); transform: none !important; }
.gradio-container:has(.mb-prog-running) button.mb-stop,
.gradio-container:has(.mb-model-busy) button.mb-stop,
.gradio-container:has(.mb-dot-busy) button.mb-stop { display: inline-flex !important; }
button.mb-icon { min-width: 42px !important; width: 42px; padding: 0 !important; font-size: 17px !important; align-self: flex-end; height: 42px; }
.mb-run { height: 50px !important; font-size: 15px !important; }
:focus-visible { outline: 2px solid var(--mb-accent); outline-offset: 2px; }
input[type="text"]:focus-visible, input[type="number"]:focus-visible, input:not([type]):focus-visible,
textarea:focus-visible, select:focus-visible { outline: none !important; }
input[type="range"] { accent-color: var(--mb-accent); }
input[type="checkbox"], input[type="radio"] { accent-color: var(--mb-accent); }

/* Mode switch (sub-level chips, deliberately lighter than the main tabs) */
.mb-seg { width: auto !important; flex: 0 0 auto !important; }
.mb-seg .wrap, .mb-seg fieldset > div { display: inline-flex !important; gap: 6px !important; padding: 0 !important;
  background: transparent !important; border: none !important; width: auto !important; flex-wrap: nowrap !important; }
.mb-seg label { padding: 7px 16px !important; border-radius: 999px !important; cursor: pointer; gap: 0 !important;
  background: transparent !important; color: var(--mb-text-2) !important; font-weight: 600; font-size: 13.5px;
  border: 1px solid var(--mb-border-strong) !important; transition: all .18s var(--mb-ease); box-shadow: none !important; margin: 0 !important; }
.mb-seg label:hover { color: var(--mb-text) !important; background: var(--mb-surface) !important; }
.mb-seg label.selected { background: var(--mb-accent-soft) !important; color: var(--mb-accent-text) !important;
  border-color: transparent !important; }
.mb-seg input[type="radio"] { display: none !important; width: 0 !important; margin: 0 !important; position: absolute; }
.mb-seg label > span { margin: 0 !important; }

/* Accordions */
.mb-acc { background: var(--mb-surface) !important; border: 1px solid var(--mb-border) !important;
  border-radius: var(--mb-radius) !important; box-shadow: var(--mb-shadow) !important; padding: 4px 8px !important; overflow: hidden; }
.mb-acc > button, .mb-acc .label-wrap { padding: 12px 12px !important; font-weight: 650 !important; font-size: 14.5px !important;
  color: var(--mb-text) !important; letter-spacing: -0.01em; border-radius: 10px; transition: background .16s var(--mb-ease); }
.mb-acc > button:hover, .mb-acc .label-wrap:hover { background: var(--mb-surface-2) !important; }
.mb-acc > div:not(.label-wrap) { padding: 4px 12px 14px !important; }
.mb-acc .icon { color: var(--mb-text-3) !important; font-size: 10px !important; width: auto !important; height: auto !important;
  transition: transform .22s var(--mb-ease) !important; margin-right: 4px; }
.mb-acc .label-wrap > span:first-child { font-weight: 650; }

/* Progress */
.mb-prog { padding: 2px 0; }
.mb-prog-row { display: flex; justify-content: space-between; gap: 12px; font-size: 13px; color: var(--mb-text-2); margin-bottom: 8px; min-height: 18px; }
.mb-prog-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; font-weight: 500; }
.mb-prog-pct { font-variant-numeric: tabular-nums; font-weight: 650; color: var(--mb-text); }
.mb-prog-track { height: 8px; border-radius: 999px; background: var(--mb-surface-3); overflow: hidden; }
.mb-prog-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--mb-accent), var(--mb-accent-2));
  transition: width .35s var(--mb-ease); position: relative; overflow: hidden; }
.mb-prog-running .mb-prog-fill::after { content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.38), transparent);
  transform: translateX(-100%); animation: mbShimmer 1.4s linear infinite; }
@keyframes mbShimmer { to { transform: translateX(100%); } }
.mb-prog-done .mb-prog-fill { background: var(--mb-ok); } .mb-prog-done .mb-prog-label { color: var(--mb-ok-text); font-weight: 600; }
.mb-prog-error .mb-prog-fill { background: var(--mb-bad); } .mb-prog-error .mb-prog-label { color: var(--mb-bad-text); font-weight: 600; }
.mb-prog-notice .mb-prog-label { color: var(--mb-warn-text); font-weight: 600; white-space: normal; }

/* Log */
.mb-log textarea { font-family: var(--font-mono) !important; font-size: 12.5px !important; line-height: 1.6 !important;
  background: var(--mb-surface-2) !important; color: var(--mb-text-2) !important; }

/* Model pill */
.mb-model { display: flex; align-items: center; gap: 10px; padding: 10px 13px; border-radius: 12px; font-size: 13.5px; font-weight: 550;
  background: var(--mb-surface-2); border: 1px solid var(--mb-border); color: var(--mb-text-2); }
.mb-model span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mb-model-ok { background: var(--mb-ok-soft); border-color: transparent; color: var(--mb-ok-text); }
.mb-model-busy { background: var(--mb-accent-soft); border-color: transparent; color: var(--mb-accent-text); }
.mb-model-error { background: var(--mb-bad-soft); border-color: transparent; color: var(--mb-bad-text); }

/* Block-weight chart */
.mb-bw { padding: 12px 12px 8px; background: var(--mb-surface-2); border: 1px solid var(--mb-border); border-radius: 12px; }
.mb-bw-chart { display: flex; align-items: flex-end; gap: 4px; height: 76px; }
.mb-bw-col { flex: 1; height: 100%; display: flex; align-items: flex-end; }
.mb-bw-bar { width: 100%; border-radius: 4px 4px 2px 2px; background: linear-gradient(180deg, var(--mb-accent-2), var(--mb-accent));
  transition: height .25s var(--mb-ease); min-height: 3px; }
.mb-bw-neg { background: var(--mb-bad); }
.mb-bw-axis { display: flex; gap: 4px; margin-top: 8px; font-size: 10.5px; letter-spacing: .08em; color: var(--mb-text-3); font-weight: 600; }
.mb-bw-axis span { text-align: center; border-top: 1px solid var(--mb-border-strong); padding-top: 5px; }
.mb-bw-error { color: var(--mb-bad-text); background: var(--mb-bad-soft); border-color: transparent; font-size: 13px; }

/* Library */
.mb-lib { display: flex; flex-direction: column; gap: 18px; }
.mb-lib-head { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase; color: var(--mb-text-3); margin-bottom: 8px; }
.mb-count { background: var(--mb-surface-3); color: var(--mb-text-2); border-radius: 999px; padding: 1px 9px; font-size: 11.5px; letter-spacing: 0; }
.mb-file { display: flex; justify-content: space-between; gap: 14px; padding: 9px 12px; border-radius: 10px; font-size: 13.5px;
  transition: background .15s var(--mb-ease); }
.mb-file:hover { background: var(--mb-surface-2); }
.mb-file-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--mb-text); font-weight: 500; }
.mb-file-size { color: var(--mb-text-3); font-variant-numeric: tabular-nums; flex: none; font-size: 12.5px; }
.mb-file-empty { color: var(--mb-text-3); font-size: 13px; padding: 6px 12px; }
.mb-pills { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 2px; }
.mb-pill { padding: 4px 11px; border-radius: 999px; font-size: 12.5px; background: var(--mb-surface-2); border: 1px solid var(--mb-border); color: var(--mb-text-2); }

/* Upload dropzone / gallery / images */
.mb-drop, .mb-drop > div { border-radius: 14px !important; }
.mb-drop button, .mb-drop .upload-container { border: 1.5px dashed var(--mb-border-strong) !important;
  background: var(--mb-surface-2) !important; border-radius: 14px !important; transition: all .2s var(--mb-ease); }
.mb-drop button:hover { border-color: var(--mb-accent) !important; background: var(--mb-accent-soft) !important; }
.mb-gallery, .mb-gallery .grid-wrap { border-radius: 14px !important; }
/* Generator preview: Gradio forces `overflow-y: scroll` on a fixed-height box, so a single 1024px image plus its
   caption (586px) overflowed a 560px box and grew a scrollbar that also cropped the picture. The box now sizes to its
   content, scrolls ONLY when more images than fit the window are shown, and never shows an empty scroll track. */
.mb-gallery, .mb-gallery .gallery-container { height: auto !important; min-height: 300px; }
.mb-gallery .grid-wrap { height: auto !important; max-height: max(360px, calc(100vh - 260px));
  overflow-y: auto !important; overflow-x: hidden !important; scrollbar-width: thin;
  scrollbar-color: var(--mb-border-strong) transparent; }
.mb-gallery .grid-wrap { scrollbar-width: none !important; max-height: max(380px, calc(100vh - 200px)); }
.mb-gallery .grid-wrap::-webkit-scrollbar { display: none; width: 0; }   /* still scrolls with wheel/touch; no bar while a preview streams in */
.mb-gallery img, .mb-preview img { border-radius: 12px; }
/* Markdown tables (health report, metadata inspector) in the app's own style */
.gradio-container .prose table { width: 100%; border-collapse: collapse !important; border: none !important; font-size: 13px; margin: 4px 0 8px; }
.gradio-container .prose th, .gradio-container .prose td { border: none !important; border-bottom: 1px solid var(--mb-border) !important;
  padding: 6px 10px !important; text-align: left; color: var(--mb-text-2); background: transparent !important; }
.gradio-container .prose th { font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; font-weight: 650; color: var(--mb-text-3); }
.gradio-container .prose tr, .gradio-container .prose thead, .gradio-container .prose tbody { border: none !important; background: transparent !important; }
.gradio-container .prose tr:last-child td { border-bottom: none !important; }
/* LoRA quality tools */
.mb-lora { padding: 10px 12px; margin: 8px 0; border: 1px solid var(--mb-border); border-radius: var(--mb-radius-sm); }
.mb-lora-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 2px; }
.mb-badge { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; letter-spacing: .02em; }
.mb-badge-ok { background: color-mix(in srgb, #10b981 18%, transparent); color: #059669; }
.mb-badge-strong { background: color-mix(in srgb, #f59e0b 20%, transparent); color: #b45309; }
.mb-badge-overcooked { background: color-mix(in srgb, #ef4444 18%, transparent); color: #dc2626; }
.dark .mb-badge-ok { color: #34d399; } .dark .mb-badge-strong { color: #fbbf24; } .dark .mb-badge-overcooked { color: #f87171; }
.mb-finds { list-style: none; margin: 4px 0 0; padding: 0; }
.mb-finds li { padding: 5px 0; font-size: 13px; line-height: 1.45; }
.mb-finds i { font-style: normal; display: inline-block; width: 1.4em; font-weight: 700; }
.mb-find-clash i { color: #dc2626; } .mb-find-reinforce i { color: #d97706; } .mb-find-info i { color: #059669; }
.mb-preset-note { font-size: 12.5px; line-height: 1.45; color: var(--mb-text-2, var(--body-text-color-subdued)); margin: -2px 0 6px; padding: 6px 10px; border-left: 2px solid var(--mb-border-strong); }
.mb-preset-note:empty { display: none; }
.mb-health { max-height: 360px; overflow-y: auto; scrollbar-width: thin; scrollbar-color: var(--mb-border-strong) transparent; }
.mb-dm-title { font-size: 12.5px; font-weight: 650; color: var(--mb-text); margin: 4px 0 6px; }
.mb-dm-title span { font-weight: 500; color: var(--mb-text-3); margin-left: 6px; }
.mb-preview { border-radius: 14px !important; overflow: hidden; }
.toast-wrap .toast-body { border-radius: 14px !important; box-shadow: var(--mb-shadow-lg) !important; }

/* Notifications bottom-right (top-right covered the Load / Run buttons) */
.toast-wrap { top: auto !important; bottom: 22px !important; right: 22px !important; flex-direction: column-reverse !important; }

/* ═══ Responsive & motion ════════════════════════════════════════════════ */
@media (max-width: 980px) {
  .mb-sticky { position: static; }
  .gradio-container { padding: 0 14px 40px !important; }
  .mb-header { flex-wrap: wrap !important; }
  .mb-chips { justify-content: flex-start; }
}
@media (max-width: 760px) {
  .mb-header > :nth-child(1) { flex: 1 1 auto !important; min-width: 0 !important; }
  .mb-header > :nth-child(2) { order: 3; flex: 1 1 100% !important; min-width: 0 !important; }
  .mb-header > :nth-child(3) { flex: 0 0 auto !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001ms !important; transition-duration: .001ms !important; }
}

/* ═══ Dropdown lists — compact rows, capped height, tidy scrollbar ═════ */
/* Gradio gives the list wrapper `min-width: fit-content`, so a long option name made the popup wider than its
   field. Pin it to the field's width and let long names wrap instead. */
div:has(> ul.option-list) { min-width: 0 !important; max-width: 100% !important; box-sizing: border-box; }
ul.option-list { min-width: 0 !important; width: 100% !important; box-sizing: border-box; max-height: min(340px, 52vh) !important; overflow-y: auto !important; overflow-x: hidden !important; padding: 4px !important;
  border-radius: 12px !important; border: 1px solid var(--mb-border-strong) !important;
  background: var(--mb-surface) !important; box-shadow: 0 12px 32px rgba(10,14,30,.28) !important;
  scrollbar-width: thin; scrollbar-color: var(--mb-border-strong) transparent; }
ul.option-list::-webkit-scrollbar { width: 8px; }
ul.option-list::-webkit-scrollbar-thumb { background: var(--mb-border-strong); border-radius: 8px; }
/* The selected highlight used to spill past the list's padding and get clipped on the right. */
ul.option-list .item { box-sizing: border-box !important; width: auto !important; max-width: 100% !important; }
/* An empty dropdown must show nothing at all (it used to leave a thin empty bar under the field). */
div:has(> ul.option-list:not(:has(> li))) { display: none !important; }
ul.option-list:not(:has(> li)) { display: none !important; }
ul.option-list .item { white-space: normal !important; overflow-wrap: anywhere; min-width: 0; padding: 5px 10px !important; margin: 1px 0 !important; border-radius: 8px !important;
  font-size: 13px !important; line-height: 1.35 !important; min-height: 0 !important; color: var(--mb-text-2) !important;
  background: transparent !important; transition: background .12s var(--mb-ease), color .12s var(--mb-ease); }
ul.option-list .item:hover, ul.option-list .item.active { background: var(--mb-surface-2) !important; color: var(--mb-text) !important; }
ul.option-list .item.selected { background: color-mix(in srgb, var(--mb-accent) 14%, transparent) !important;
  color: var(--mb-text) !important; font-weight: 600; }
ul.option-list .inner-item { width: 14px; display: inline-block; color: var(--mb-accent); }


/* ═══ Small motion: push in / push out, expand / collapse, tab switch ═══════════
   Everything here is cosmetic and short (<= 300 ms). "Reduce animations" in Settings and the system
   reduced-motion setting both switch it off (see the rules at the end of the motion section above). */
@keyframes mbRise  { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes mbDrop  { from { opacity: 0; transform: translateY(-6px) scaleY(.96); } to { opacity: 1; transform: none; } }
@keyframes mbPop   { from { opacity: 0; transform: scale(.94); } to { opacity: 1; transform: none; } }
@keyframes mbSlideIn { from { opacity: 0; transform: translateX(14px); } to { opacity: 1; transform: none; } }
@keyframes mbCheck { 0% { transform: scale(.7); } 60% { transform: scale(1.15); } 100% { transform: scale(1); } }

/* buttons: lift on hover (push out), press down on click (push in), settle back */
button:not(:disabled):not(.mb-pad-node):active { transform: scale(.965) translateY(0) !important; transition-duration: .07s !important; }
button.secondary:hover:not(:disabled), button.mb-ghost:hover:not(:disabled) { transform: translateY(-1px); }

/* tabs: the label eases in, the selected tab nudges up, the panel rises into place */
button[role="tab"] { transition: color .18s var(--mb-ease), background .18s var(--mb-ease), transform .18s var(--mb-ease) !important; }
button[role="tab"]:hover:not(.selected) { transform: translateY(-1px); }
button[role="tab"].selected { animation: mbPop .22s var(--mb-ease); }

/* accordions (expand / collapse): the body drops open, the arrow turns */
.mb-acc > div:not(.label-wrap), .mb-acc .label-wrap + div { animation: mbDrop .22s var(--mb-ease); transform-origin: top; }
.mb-acc .label-wrap:active { transform: scale(.992); }

/* dropdown lists and popovers pop out of the field */
ul.option-list { animation: mbDrop .16s var(--mb-ease); transform-origin: top; }
ul.option-list li { transition: background .12s var(--mb-ease), padding-left .12s var(--mb-ease); }
ul.option-list li:hover { padding-left: 14px; }

/* things that appear: notices, results, galleries, toasts, groups switched on by a radio */
.mb-result, .mb-sec-grp, .gallery-item, .prose.mb-out { animation: mbRise .24s var(--mb-ease); }
/* notifications: toasts spring in from the right and settle, take their kind's colour as an edge, lift on hover, and the
   icon pops a beat later. (Gradio animates the toast leaving; its own transition lives on .toast-item, so we only
   animate the body inside it.) Inline notices rise in and give one soft pulse so they are noticed. */
@keyframes mbToastIn { 0% { opacity: 0; transform: translateX(44px) scale(.95); } 55% { opacity: 1; transform: translateX(-5px) scale(1.01); }
                       100% { opacity: 1; transform: none; } }
@keyframes mbPulse { 0% { box-shadow: 0 0 0 0 var(--mb-pulse, color-mix(in srgb, var(--mb-accent) 35%, transparent)); } 100% { box-shadow: 0 0 0 12px transparent; } }
.toast-body { animation: mbToastIn .42s cubic-bezier(.2,.8,.3,1) both;
  border-left: 3px solid var(--toast-color, var(--mb-accent)) !important;
  transition: transform .16s var(--mb-ease), box-shadow .16s var(--mb-ease) !important; }
.toast-body:hover { transform: translateY(-2px); box-shadow: var(--mb-shadow-lg) !important; }
.toast-body .toast-icon { animation: mbCheck .5s .18s var(--mb-ease) both; }
.toast-body .toast-close:hover { transform: rotate(90deg) scale(1.1) !important; }
.mb-notice { animation: mbRise .26s var(--mb-ease), mbPulse .9s .1s ease-out 1; }
.mb-notice-ok { --mb-pulse: rgba(22,163,74,.35); }
.mb-notice-bad { --mb-pulse: rgba(229,72,77,.38); }
.mb-card { transition: box-shadow .2s var(--mb-ease), border-color .2s var(--mb-ease), transform .2s var(--mb-ease); }
.mb-card:hover { box-shadow: 0 8px 24px -14px rgba(15,20,36,.28); }

/* radios and checkboxes pop when ticked */
input[type="radio"]:checked, input[type="checkbox"]:checked { animation: mbCheck .22s var(--mb-ease); }

/* the lock screen and Lock button */
.mb-lock-btn:hover:not(:disabled) { transform: translateY(-1px); }
"""
