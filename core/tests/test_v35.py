"""v3.5: DNA progress bars, the rolling start screen, size tiles, clip skip, empty pickers, the last-image flash."""
import logging
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (test workspace)
import app
import dna
import engine
import ui_parts as ui

ROOT = Path(__file__).resolve().parents[1]


class DnaTests(unittest.TestCase):
    def test_every_bar_is_the_dna_bar(self):
        out = ui.progress_html(42, 'Merging', 'running')
        self.assertIn('class="mb-dna mb-dna-running"', out)
        self.assertIn('data-live="1"', out)
        self.assertIn('data-live="0"', ui.progress_html(100, 'Done', 'done'))

    def test_strand_stops_at_the_percentage(self):
        last_x = lambda d: float(d.rsplit('L', 1)[1].split()[0])      # noqa: E731
        self.assertEqual(dna.strand(0, 0), '')
        self.assertAlmostEqual(last_x(dna.strand(0, 50)), dna.W / 2, delta=0.1)
        self.assertAlmostEqual(last_x(dna.strand(0, 100)), dna.W, delta=0.1)

    def test_two_bars_never_share_gradient_ids(self):
        ids = lambda s: s.split('<linearGradient id="')[1].split('"')[0]     # noqa: E731
        self.assertNotEqual(ids(dna.bar_svg(1)), ids(dna.bar_svg(1)))

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_script_is_valid_javascript(self):
        js = dna.head_html().split('<script id="mb-dna-js">')[1].split('</script>')[0]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'd.js'
            p.write_text(js, encoding='utf-8')
            r = subprocess.run(['node', '--check', str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class ClipSkipTests(unittest.TestCase):
    def test_sd15_counts_like_a1111(self):
        self.assertEqual([engine.diffusers_clip_skip(n, False) for n in (1, 2, 3, 4)], [None, 1, 2, 3])

    def test_sdxl_counts_like_forge(self):
        # diffusers already starts from the second-to-last layer on SDXL: 1 and 2 must both leave it alone
        self.assertEqual([engine.diffusers_clip_skip(n, True) for n in (1, 2, 3, 4)], [None, None, 1, 2])


class PickerAndSizeTests(unittest.TestCase):
    def test_empty_pickers_show_none_and_none_means_missing(self):
        with mock.patch.object(app, 'transformer_file_choices', return_value=[]), \
                mock.patch.object(app, 'part_file_choices', return_value=[]):
            for upd in app.on_transformer_choices('krea2_turbo', None, None, None):
                self.assertEqual((upd['value'], upd['choices']), ('None', ['None']))
        self.assertIsNone(app._resolve_part('None', ROOT))

    def test_a_file_replaces_none_once_downloaded(self):
        with mock.patch.object(app, 'transformer_file_choices', return_value=['m.safetensors']), \
                mock.patch.object(app, 'part_file_choices', return_value=['p.safetensors']):
            out = app.on_transformer_choices('zimage_turbo', 'None', 'None', 'None')
        self.assertEqual([u['value'] for u in out], ['m.safetensors', 'p.safetensors', 'p.safetensors'])

    def test_every_size_has_a_tile_with_its_ratio_and_pixels(self):
        self.assertEqual([v for _label, v in app.RES_TILES], list(app.RES_PRESETS))
        for label, key in app.RES_TILES:
            w, h = app.RES_PRESETS[key]
            ratio, pixels = label.split('\n')
            a, b = (int(x) for x in ratio.split(':'))
            self.assertAlmostEqual(a / b, w / h, delta=0.07 * w / h)
            self.assertEqual(pixels, f'{w}×{h}')


class NoticeTests(unittest.TestCase):
    def test_only_the_torchvision_notice_is_dropped(self):
        log = logging.getLogger('transformers.utils.import_utils')
        def kept(msg):
            rec = logging.LogRecord(log.name, logging.WARNING, __file__, 1, msg, (), None)
            return bool(log.filter(rec))
        self.assertFalse(kept('`CLIPImageProcessor` requires torchvision (not installed); falling back to `X`'))
        self.assertTrue(kept('something else went wrong'))


class LastImageTests(unittest.TestCase):
    def test_last_picture_waits_for_the_stage_to_go(self):
        from PIL import Image

        class Session:
            loaded_name, arch, perf_mode, pipe = 'm', 'sd15', 'auto', object()

            def generate_stream(self, *a, **k):
                for i in range(int(a[7])):
                    yield 'image', Image.new('RGB', (64, 64)), i, i

        for n in (1, 3):
            outs = list(app.do_generate(Session(), 'p', '', 4, 7, 512, 512, 1, n, 1, 'DPM++ 2M Karras'))
            for gallery, _log, _tok, prog, _btn in outs:
                if 'mb-stage' in prog:                       # the loading stage is on screen
                    self.assertLess(len(gallery.get('value') or []), n)
            self.assertEqual(len(outs[-1][0]['value']), n)
            self.assertNotIn('mb-stage', outs[-1][3])


if __name__ == '__main__':
    unittest.main()
