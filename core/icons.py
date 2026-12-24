"""v2.7: the app's own icon set (24x24 line icons, drawn for Model Breeder) used in place of words where a symbol is
clear enough. Icons are painted with CSS masks, so they take the text colour, follow the accent/theme, and never touch
the button's text (translations keep working)."""
from urllib.parse import quote

# name -> inner SVG (stroke icons; circles use <circle>). All drawn on a 24x24 grid.
ICONS = {
    'merge': '<path d="M5 4c0 8 7 6 7 16"/><path d="M19 4c0 8-7 6-7 16"/><circle cx="12" cy="20" r="1.2"/>',
    'generate': '<path d="M11 3l1.9 5.4L18 10l-5.1 1.6L11 17l-1.9-5.4L4 10l5.1-1.6z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
    'quantize': '<path d="M4 5h16"/><path d="M6 9.5h12"/><path d="M8.5 14h7"/><path d="M11 18.5h2"/>',
    'library': '<path d="M5 4h4v16H5z"/><path d="M11 4h4v16h-4z"/><path d="M17.3 5.6l3.4 13.2-3.4.9-3.4-13.2z"/>',
    'settings': '<path d="M4 7h9"/><path d="M17 7h3"/><circle cx="15" cy="7" r="2"/><path d="M4 17h3"/><path d="M11 17h9"/><circle cx="9" cy="17" r="2"/>',
    'checkpoints': '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5"/><path d="M12 12v9"/>',
    'lora': '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 12.5l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
    'vae': '<path d="M4 8h13"/><path d="M13 4l4 4-4 4"/><path d="M20 16H7"/><path d="M11 12l-4 4 4 4"/>',
    'gallery': '<path d="M4 5h16v14H4z"/><path d="M4 16l5-5 4 4 2.5-2.5L20 17"/><circle cx="15.5" cy="9" r="1.2"/>',
    'updates': '<path d="M12 4v11"/><path d="M7 11l5 5 5-5"/><path d="M5 20h14"/>',
    'eco': '<path d="M5 19c0-9 5-14 15-14 0 10-5 15-14 15"/><path d="M5 19l8-8"/>',
    'balanced': '<path d="M12 4v16"/><path d="M7 20h10"/><path d="M5 8h14"/><path d="M5 8l-3 6a3 3 0 0 0 6 0z"/><path d="M19 8l-3 6a3 3 0 0 0 6 0z"/>',
    'turbo': '<path d="M13 3L5 14h6l-1 7 8-11h-6z"/>',
    'extreme': '<path d="M12 3c1 4 5 5 5 10a5 5 0 0 1-10 0c0-2 1-3 2-4 0 2 1 3 2 3 0-3-1-5 1-9z"/>',
    'stop': '<path d="M6.5 6.5h11v11h-11z"/>',
    'quit': '<path d="M12 3v8"/><path d="M6.6 6.6a8 8 0 1 0 10.8 0"/>',
    'run': '<path d="M7 4.5l12 7.5-12 7.5z"/>',
    'trash': '<path d="M5 7h14"/><path d="M10 7V4h4v3"/><path d="M7 7l1 13h8l1-13"/><path d="M10.5 11v5"/><path d="M13.5 11v5"/>',
}


def data_uri(name: str) -> str:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" '
           'stroke-linecap="round" stroke-linejoin="round">' + ICONS[name] + '</svg>')
    return 'data:image/svg+xml,' + quote(svg, safe="/:=' ")


# CSS selector -> icon. Tab buttons are found by the ids set in app.py; radio pills by their (English) value.
TARGETS = {
    '#mb-tab-merge-button': 'merge', '#mb-tab-generate-button': 'generate', '#mb-tab-quantize-button': 'quantize',
    '#mb-tab-library-button': 'library', '#mb-tab-settings-button': 'settings',
    '#mb-sub-files-button': 'library', '#mb-sub-download-button': 'updates',
    '#mb-sub-generator-button': 'generate', '#mb-sub-gallery-button': 'gallery',
    '#mb-set-tab-general-button': 'settings', '#mb-set-tab-updates-button': 'updates',
    'label:has(> input[value="Checkpoints"]) > span': 'checkpoints', 'label:has(> input[value="LoRA"]) > span': 'lora',
    'label:has(> input[value="VAE"]) > span': 'vae',
    'label:has(> input[value="Eco"]) > span': 'eco', 'label:has(> input[value="Balanced"]) > span': 'balanced',
    'label:has(> input[value="Turbo"]) > span': 'turbo', 'label:has(> input[value="Extreme"]) > span': 'extreme',
    'button.mb-stop': 'stop', 'button.mb-quit': 'quit', 'button.mb-run': 'run',
}


def css() -> str:
    out = ['/* v2.7 icons */',
           '.mb-ico-base{content:"";display:inline-block;width:1.1em;height:1.1em;margin-right:.45em;'
           'vertical-align:-.17em;background-color:currentColor;-webkit-mask:var(--ico) center/contain no-repeat;'
           'mask:var(--ico) center/contain no-repeat;flex:none}']
    for sel, name in TARGETS.items():
        out.append(f'{sel}::before{{content:"";display:inline-block;width:1.1em;height:1.1em;margin-right:.45em;'
                   f'vertical-align:-.17em;background-color:currentColor;flex:none;'
                   f'-webkit-mask:url("{data_uri(name)}") center/contain no-repeat;'
                   f'mask:url("{data_uri(name)}") center/contain no-repeat}}')
    out.append('#mb-tab-merge-button,#mb-tab-generate-button,#mb-tab-quantize-button,#mb-tab-library-button,'
               '#mb-tab-settings-button{display:inline-flex;align-items:center}')
    bin_uri = data_uri('trash')
    out.append('.mb-bridge{display:none !important}')
    out.append('.mb-file{align-items:center}.mb-file-name{flex:1;min-width:0}')
    out.append('.mb-file-del{flex:none;box-sizing:border-box;padding:0 !important;min-width:0;width:28px !important;height:28px;margin-left:8px;border:0;border-radius:8px;cursor:pointer;'
               'background:transparent;color:var(--mb-text-2);opacity:0;transition:opacity .15s,background .15s,color .15s;'
               'display:inline-flex;align-items:center;justify-content:center}')
    out.append(f'.mb-file-del::before{{content:"";flex:none;display:block;width:16px;height:16px;background-color:currentColor;'
               f'-webkit-mask:url("{bin_uri}") center/contain no-repeat;mask:url("{bin_uri}") center/contain no-repeat}}')
    out.append('.mb-file:hover .mb-file-del,.mb-file-del:focus-visible{opacity:1}'
               '.mb-file-del:hover{background:rgba(229,72,77,.14);color:#e5484d}'
               '@media (hover:none){.mb-file-del{opacity:.7}}')
    out.append('.mb-oneclick-off{display:none;background:none;border:0;padding:4px 0;cursor:pointer;'
               'text-decoration:underline;color:var(--mb-text-2);font-size:13px}'
               'html.mb-oneclick-on .mb-oneclick-off{display:inline-block}')
    out.append('.mb-sound-test{cursor:pointer;background:transparent;color:var(--mb-text-2);border:1px solid var(--mb-text-2);'
               'border-radius:var(--mb-radius-sm);padding:5px 12px;font-size:13px}'
               '.mb-sound-test:hover{color:var(--mb-accent);border-color:var(--mb-accent)}')
    return '\n'.join(out)
