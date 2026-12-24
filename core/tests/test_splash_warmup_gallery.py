"""Start-up splash, background warm-up and the generator preview box."""
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import splash
import ui_parts
import warmup

ROOT = Path(__file__).resolve().parent.parent


class WarmupTests(unittest.TestCase):
    def setUp(self):
        warmup.reset()

    tearDown = setUp

    def _fake_import(self, boom_on=None):
        calls = []

        def imp(name):
            calls.append(name)
            if boom_on and name == boom_on:
                raise RuntimeError('boom')
            return mock.MagicMock()
        imp.calls = calls
        return imp

    def test_success_runs_every_step_and_records_time(self):
        imp = self._fake_import()
        with mock.patch.object(warmup.guards, 'gpu_status'), mock.patch.object(warmup.guards, 'cpu_percent'):
            self.assertEqual(warmup.run(available_ram=lambda: 16e9, import_module=imp), 'done')
        self.assertEqual(warmup.STATE['steps'], ['system probes', 'diffusers', 'pipelines'])
        self.assertIsNotNone(warmup.STATE['seconds']); self.assertIn('diffusers', imp.calls)

    def test_skipped_when_disabled(self):
        imp = self._fake_import()
        self.assertEqual(warmup.run(available_ram=lambda: 16e9, import_module=imp,
                                    environ={'MODEL_BREEDER_WARMUP': '0'}), 'skipped')
        self.assertEqual(imp.calls, [])                       # nothing imported

    def test_skipped_on_low_ram_so_merging_keeps_its_memory(self):
        imp = self._fake_import()
        self.assertEqual(warmup.run(available_ram=lambda: 2e9, import_module=imp), 'skipped')
        self.assertEqual(imp.calls, []); self.assertIn('RAM', warmup.STATE['reason'])

    def test_unknown_ram_does_not_block_warmup(self):
        with mock.patch.object(warmup.guards, 'gpu_status'), mock.patch.object(warmup.guards, 'cpu_percent'):
            self.assertEqual(warmup.run(available_ram=lambda: None, import_module=self._fake_import()), 'done')

    def test_missing_diffusers_is_a_normal_skip(self):
        def imp(name):
            raise ImportError(name)
        self.assertEqual(warmup.run(available_ram=lambda: 16e9, import_module=imp), 'skipped')
        self.assertIn('not installed', warmup.STATE['reason'])

    def test_a_failing_step_never_raises(self):
        with mock.patch.object(warmup.guards, 'gpu_status', side_effect=OSError('smi died')):
            self.assertEqual(warmup.run(available_ram=lambda: 16e9, import_module=self._fake_import()), 'failed')
        self.assertFalse(warmup.is_warming())                 # the header chip can never get stuck

    def test_done_is_idempotent(self):
        imp = self._fake_import()
        with mock.patch.object(warmup.guards, 'gpu_status'), mock.patch.object(warmup.guards, 'cpu_percent'):
            warmup.run(available_ram=lambda: 16e9, import_module=imp)
            n = len(imp.calls)
            self.assertEqual(warmup.run(available_ram=lambda: 16e9, import_module=imp), 'done')
        self.assertEqual(len(imp.calls), n)

    def test_thread_reports_warming_until_finished(self):
        gate, started = threading.Event(), threading.Event()

        def slow_run(log=None):
            warmup._set(state='running'); started.set(); gate.wait(5)
            warmup._set(state='done')
            return 'done'
        with mock.patch.object(warmup, 'run', side_effect=slow_run):
            t = warmup.start_thread(delay=0)
            self.assertTrue(warmup.is_warming())              # pending/running right away
            self.assertTrue(started.wait(5)); self.assertTrue(warmup.is_warming())
            gate.set(); t.join(5)
        self.assertFalse(warmup.is_warming())

    def test_thread_is_a_daemon_and_disabled_returns_none(self):
        with mock.patch.dict(warmup.os.environ, {'MODEL_BREEDER_WARMUP': 'off'}):
            self.assertIsNone(warmup.start_thread(delay=0))
        self.assertEqual(warmup.STATE['state'], 'skipped')
        with mock.patch.object(warmup, 'run'):
            t = warmup.start_thread(delay=0); t.join(5)
        self.assertTrue(t.daemon)

    def test_header_chip_only_while_warming(self):
        warmup._set(state='running')
        self.assertIn('Warming up', ui_parts.status_chips_html())
        warmup._set(state='done')
        self.assertNotIn('Warming up', ui_parts.status_chips_html())


class SplashTests(unittest.TestCase):
    def test_head_contains_style_and_script(self):
        h = splash.head_html({})
        self.assertIn('<style id="mb-splash-css">', h); self.assertIn('<script id="mb-splash-js">', h)
        self.assertNotRegex(h, r'__(FIRST|REPEAT|WARM|HARD|FADE)__')          # every placeholder substituted

    def test_can_be_disabled(self):
        for v in ('0', 'false', 'off', 'no'):
            self.assertEqual(splash.head_html({'MODEL_BREEDER_SPLASH': v}), '')

    def test_timing_is_ordered_and_bounded(self):
        self.assertLessEqual(splash.REPEAT_MIN_MS, splash.FIRST_MIN_MS)
        self.assertLess(splash.FIRST_MIN_MS, splash.WARM_WAIT_CAP_MS)
        self.assertLess(splash.WARM_WAIT_CAP_MS + splash.FADE_OUT_MS, splash.HARD_CAP_MS + 2000)
        self.assertLessEqual(splash.HARD_CAP_MS, 12000)
        self.assertGreaterEqual(splash.FADE_OUT_MS, 800)                       # slow, as asked

    def test_safety_valves_present(self):
        h = splash.head_html({})
        for needle in ('nosplash', 'prefers-reduced-motion', 'sessionStorage', 'setTimeout(finish,HARD)',
                       'Warming up', 'el.remove()', 'pointer-events:none'):
            self.assertIn(needle, h)

    def test_only_compositor_friendly_properties_are_animated(self):
        css = splash._CSS
        for bad in ('animation:mbSpWidth', 'transition:width', 'transition:height', 'transition:left'):
            self.assertNotIn(bad, css)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_javascript_is_syntactically_valid(self):
        h = splash.head_html({})
        js = re.search(r'<script id="mb-splash-js">(.*)</script>', h, re.S).group(1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.js'; p.write_text(js, encoding='utf-8')
            r = subprocess.run(['node', '--check', str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_app_passes_head_and_starts_warmup(self):
        src = (ROOT / 'app.py').read_text(encoding='utf-8')
        self.assertIn('head=settings.head_html() + security.head_html() + dialogs.head_html(str(DATA_DIR)) + library_js.head_html() + sound_js.head_html() + relpage.head_html(dialogs.APP_VERSION) + updater.head_html() + i18n.head_html() + dna.head_html() + splash.head_html()', src)
        self.assertIn('warmup.start_thread(', src)
        self.assertLess(src.index('warmup.start_thread('), src.index('head=settings.head_html() + security.head_html() + dialogs.head_html(str(DATA_DIR)) + library_js.head_html() + sound_js.head_html() + relpage.head_html(dialogs.APP_VERSION) + updater.head_html() + i18n.head_html() + dna.head_html() + splash.head_html()'))


class GalleryTests(unittest.TestCase):
    def test_gallery_has_no_fixed_height(self):
        src = (ROOT / 'app.py').read_text(encoding='utf-8')
        m = re.search(r'gen_gallery = gr\.Gallery\((.*?)\)\n', src, re.S)
        self.assertIn('height=None', m.group(1)); self.assertNotIn('height=560', src)

    def test_css_scrolls_only_when_needed(self):
        import theme
        self.assertRegex(theme.CSS, r'\.mb-gallery \.grid-wrap \{[^}]*overflow-y: auto !important')
        self.assertRegex(theme.CSS, r'\.mb-gallery \.grid-wrap \{[^}]*height: auto !important')
        self.assertNotRegex(theme.CSS, r'\.mb-gallery[^{]*\{[^}]*overflow-y: scroll')

    def test_columns_grow_so_eight_images_fit(self):
        import app
        cols = {n: app._gallery_update([object()] * n)['columns'] for n in range(0, 9)}
        self.assertEqual([cols[n] for n in range(0, 5)], [2] * 5)
        self.assertEqual([cols[n] for n in range(5, 9)], [3] * 4)
        self.assertEqual(len(app._gallery_update([1, 2, 3])['value']), 3)


if __name__ == '__main__':
    unittest.main()
