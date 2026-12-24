"""v2.3: image metadata, Gallery sub-tab, live stage (no bar), notifications, extra LoRA slots."""
import base64
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import app
import dialogs
import i18n
import imagemeta
import ui_parts as ui
from theme import CSS


def _meta(**kw):
    base = dict(steps=28, cfg=7.0, seed=123, width=512, height=768, sampler='DPM++ 2M Karras',
                model='m.safetensors', clip_skip=2, arch='sdxl', perf='Auto', version='2.3')
    base.update(kw)
    return imagemeta.build('1girl, masterpiece', 'lowres', **base)


def _png(path, meta=None, size=(64, 96)):
    im = Image.new('RGB', size, (10, 120, 200))
    if meta is None:
        im.save(str(path))
    else:
        im.save(str(path), pnginfo=imagemeta.pnginfo(meta))
    return path


class ImageMetaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_round_trip_png_chunks(self):
        p = _png(self.tmp / 'a.png', _meta())
        with Image.open(str(p)) as im:
            self.assertIn('parameters', im.text)
            self.assertIn('model_breeder', im.text)
        got = imagemeta.read(p)
        self.assertEqual(got['prompt'], '1girl, masterpiece')
        self.assertEqual(got['negative'], 'lowres')
        self.assertEqual((got['steps'], got['cfg'], got['seed']), (28, 7.0, 123))
        self.assertEqual(got['model'], 'm.safetensors')
        self.assertEqual(got['clip_skip'], 2)

    def test_a1111_text_is_standard(self):
        text = imagemeta.to_a1111(_meta())
        self.assertTrue(text.startswith('1girl, masterpiece\nNegative prompt: lowres\nSteps: 28, Sampler: DPM++ 2M Karras'))
        self.assertIn('CFG scale: 7', text)
        self.assertIn('Seed: 123', text)
        self.assertIn('Size: 512x768', text)
        self.assertIn('Clip skip: 2', text)

    def test_parses_foreign_a1111_block_when_json_is_missing(self):
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text('parameters', 'a cat\nNegative prompt: blurry\nSteps: 20, Sampler: Euler a, CFG scale: 6.5, '
                                    'Seed: 99, Size: 640x448, Model hash: abc123, Model: foo, Clip skip: 2')
        p = self.tmp / 'x.png'
        Image.new('RGB', (8, 8)).save(str(p), pnginfo=info)
        got = imagemeta.read(p)
        self.assertEqual(got['prompt'], 'a cat')
        self.assertEqual(got['negative'], 'blurry')
        self.assertEqual((got['steps'], got['cfg'], got['seed']), (20, 6.5, 99))
        self.assertEqual((got['width'], got['height']), (640, 448))
        self.assertEqual(got['sampler'], 'Euler a')
        self.assertEqual(got['clip_skip'], 2)

    def test_missing_or_broken_metadata_never_raises(self):
        self.assertIsNone(imagemeta.read(_png(self.tmp / 'plain.png')))
        self.assertIsNone(imagemeta.read(self.tmp / 'nope.png'))
        bad = self.tmp / 'bad.png'
        bad.write_bytes(b'not an image')
        self.assertIsNone(imagemeta.read(bad))
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text('model_breeder', '{not json')
        p = self.tmp / 'j.png'
        Image.new('RGB', (8, 8)).save(str(p), pnginfo=info)
        self.assertIsNone(imagemeta.read(p))

    def test_info_html_escapes_everything(self):
        evil = imagemeta.build('<script>alert(1)</script>', '<img src=x onerror=1>', steps=1, cfg=1, seed=1,
                               width=64, height=64, model='"><b>m</b>', version='2.3')
        out = imagemeta.info_html(evil, '<x>.png')
        self.assertNotIn('<script', out)
        self.assertNotIn('<img', out)
        self.assertNotIn('<b>m</b>', out)
        self.assertIn('&lt;script&gt;', out)
        self.assertIn('no Model Breeder', imagemeta.info_html(None))

    def test_local_paths_are_reduced_to_a_name(self):
        for raw, want in (('C:\\Users\\Rare\\models\\my-repo', 'my-repo'), ('/home/rare/x/model_dir/', 'model_dir'),
                          ('Tongyi-MAI/Z-Image-Turbo', 'Tongyi-MAI/Z-Image-Turbo'), ('a.safetensors', 'a.safetensors')):
            self.assertEqual(imagemeta.safe_model_name(raw), want)

    def test_settings_from_is_clamped(self):
        vals = imagemeta.settings_from({'prompt': 'p', 'negative': 'n', 'steps': 9999, 'cfg': -5, 'seed': 7,
                                        'width': 100000, 'height': 10, 'clip_skip': 'x'})
        self.assertEqual(vals['steps'], 150)
        self.assertEqual(vals['cfg'], 0)
        self.assertEqual(vals['width'], 4096)
        self.assertEqual(vals['height'], 64)
        self.assertNotIn('clip_skip', vals)
        self.assertIsNone(imagemeta.settings_from(None))

    def test_listing_and_thumbnails(self):
        a = _png(self.tmp / 'a.png', size=(800, 1200))
        _png(self.tmp / "b.png")
        (self.tmp / 'note.txt').write_text('x')
        import os
        os.utime(a, (time.time() - 100,) * 2)
        files = imagemeta.list_images(self.tmp)
        self.assertEqual([f.name for f in files], ['b.png', 'a.png'])
        self.assertEqual(len(imagemeta.list_images(self.tmp, limit=1)), 1)
        cache = self.tmp / 'cache'
        t = imagemeta.thumbnail(a, cache)
        self.assertTrue(t.exists())
        with Image.open(str(t)) as im:
            self.assertLessEqual(max(im.size), imagemeta.THUMB_PX)
        self.assertEqual(imagemeta.thumbnail(a, cache), t)                # cached
        self.assertIsNone(imagemeta.thumbnail(self.tmp / 'missing.png', cache))
        self.assertEqual(imagemeta.list_images(self.tmp / 'nodir'), [])


class StageTests(unittest.TestCase):
    def test_stage_has_percent_and_no_bar(self):
        out = ui.gen_stage_html(42, '', 512, 768)
        self.assertIn('<b>42</b>', out)
        self.assertNotIn('<svg', out)
        self.assertNotIn('mb-dna', out)
        self.assertIn('mb-prog-running', out)               # keeps Stop visible and the App lock from locking mid-job
        self.assertIn('aspect-ratio:512/768', out)

    def test_stage_preview_and_hostile_values(self):
        jpg = io.BytesIO()
        Image.new('RGB', (8, 8)).save(jpg, 'JPEG')
        b64 = base64.b64encode(jpg.getvalue()).decode()
        self.assertIn('data:image/jpeg;base64,' + b64, ui.gen_stage_html(5, b64))
        self.assertNotIn('data:image', ui.gen_stage_html(5, '"><script>alert(1)</script>'))
        self.assertIn('<b>100</b>', ui.gen_stage_html(999))
        self.assertIn('<b>0</b>', ui.gen_stage_html('abc', '', 'x', None))

    def test_progress_html_can_drop_the_bar(self):
        self.assertIn('mb-dna', ui.progress_html(50, 'x', 'running'))
        out = ui.progress_html(50, 'x', 'running', bar=False)
        self.assertNotIn('mb-dna', out)
        self.assertNotIn('50%', out)

    def test_adapter_shows_stage_while_running_then_caption(self):
        import gradio as gr

        def fake(*a, **k):
            yield [], 'working', None, (30, '', 512, 512), gr.update(interactive=False)
            yield [], '✓ done', None, 100, gr.update(interactive=True)
        with mock.patch.object(app, '_toast'):
            outs = list(app._gen_adapter(fake)())
        self.assertIn('mb-stage', outs[0][3])
        self.assertIn('<b>30</b>', outs[0][3])
        self.assertEqual(outs[0][4]['value'], 'Generating…')
        self.assertNotIn('mb-stage', outs[1][3])
        self.assertNotIn('mb-dna', outs[1][3])

    def test_stage_css_and_reduced_motion(self):
        for token in ('.mb-stage', '.mb-stage-pct', 'mbStageDrift', 'blur('):
            self.assertIn(token, CSS)
        self.assertRegex(CSS, r'prefers-reduced-motion[^{]*\{[^}]*\.mb-stage-img')


class GenerateMetadataTests(unittest.TestCase):
    def test_do_generate_embeds_metadata(self):
        tmp = Path(tempfile.mkdtemp())

        class Sess:
            pipe = object()
            loaded_name = 'model.safetensors'
            arch = 'sdxl'
            perf_mode = 'Auto'

            def generate_stream(self, prompt, neg, steps, cfg, w, h, seed, n, clip, sched, pcb, lcb,
                                cancel_token=None, preview_cb=None):
                pcb(0.5)
                preview_cb(Image.new('RGB', (16, 16)), 0)
                yield 'image', Image.new('RGB', (64, 64), (1, 2, 3)), 0, 777
        with mock.patch.object(app, 'OUTPUT_IMAGES_DIR', tmp), mock.patch.object(app, '_toast'):
            outs = list(app.do_generate(Sess(), 'a red fox', 'blurry', 20, 6.5, 64, 64, 777, 1, 2, 'Euler a'))
        files = list(tmp.glob('*.png'))
        self.assertEqual(len(files), 1)
        got = imagemeta.read(files[0])
        self.assertEqual(got['prompt'], 'a red fox')
        self.assertEqual(got['negative'], 'blurry')
        self.assertEqual((got['steps'], got['cfg'], got['seed']), (20, 6.5, 777))
        self.assertEqual(got['model'], 'model.safetensors')
        self.assertEqual(got['sampler'], 'Euler a')
        self.assertTrue(got['app'].endswith(dialogs.APP_VERSION))
        # no 0-100 bar anywhere in what the UI is sent
        self.assertFalse(any('mb-dna' in str(o[3]) for o in outs))

    def test_image_is_saved_even_if_metadata_fails(self):
        tmp = Path(tempfile.mkdtemp())

        class Sess:
            pipe = object()
            loaded_name = arch = perf_mode = None

            def generate_stream(self, *a, cancel_token=None, preview_cb=None, **k):
                yield 'image', Image.new('RGB', (32, 32)), 0, 5
        with mock.patch.object(app, 'OUTPUT_IMAGES_DIR', tmp), mock.patch.object(app, '_toast'), \
                mock.patch.object(imagemeta, 'pnginfo', side_effect=RuntimeError('boom')):
            list(app.do_generate(Sess(), 'p', 'n', 10, 5, 32, 32, 5, 1, 1, 'Euler a'))
        self.assertEqual(len(list(tmp.glob('*.png'))), 1)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / 'images'
        self.out.mkdir()
        self.cache = self.tmp / 'cache'
        _png(self.out / 'a.png', _meta())
        _png(self.out / 'plain.png')
        p = mock.patch.object(app, 'OUTPUT_IMAGES_DIR', self.out)
        c = mock.patch.object(app, '_CACHE_DIR', self.cache)
        p.start(), c.start()
        self.addCleanup(p.stop)
        self.addCleanup(c.stop)

    def test_refresh_lists_thumbnails_not_originals(self):
        upd, paths, note = app.gallery_refresh()
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(upd['value']), 2)
        for thumb, _cap in upd['value']:
            self.assertIn('mb-thumbs', thumb)
        self.assertIn('2 picture', note)

    def test_empty_folder_message(self):
        for f in self.out.iterdir():
            f.unlink()
        upd, paths, note = app.gallery_refresh()
        self.assertEqual(paths, [])
        self.assertIn('No pictures yet', note)

    def _select(self, paths, idx):
        return app.gallery_select(paths, mock.Mock(index=idx))

    def test_select_shows_metadata(self):
        _u, paths, _n = app.gallery_refresh()
        by_name = {Path(p).name: i for i, p in enumerate(paths)}
        full, meta_html, sel = self._select(paths, by_name['a.png'])
        self.assertIsInstance(full, Image.Image)
        self.assertIn('1girl, masterpiece', meta_html)
        self.assertEqual(Path(sel).name, 'a.png')
        _f, none_html, _s = self._select(paths, by_name['plain.png'])
        self.assertIn('no Model Breeder', none_html)

    def test_select_refuses_paths_outside_the_output_folder(self):
        outside = _png(self.tmp / 'outside.png', _meta())
        _f, html_out, sel = self._select([str(outside)], 0)
        self.assertIsNone(sel)
        _f, _h, sel = self._select(['..'], 5)               # bad index
        self.assertIsNone(sel)

    def test_use_settings_fills_generator(self):
        with mock.patch.object(app, '_toast'):
            res = app.gallery_use_settings(str(self.out / 'a.png'))
        self.assertEqual(len(res), 9)
        self.assertEqual(res[0]['value'], '1girl, masterpiece')
        self.assertEqual(res[2]['value'], 28)
        self.assertEqual(res[6]['value'], 123)
        with mock.patch.object(app, '_toast') as t:
            res = app.gallery_use_settings(str(self.out / 'plain.png'))
            t.assert_called_once()
        self.assertEqual(len(res), 9)


class NotificationTests(unittest.TestCase):
    def test_toast_css_shows_long_text_in_full(self):
        self.assertIn('.toast-body .toast-message-text', CSS)
        self.assertNotIn('line-clamp: 2', CSS)
        self.assertRegex(CSS, r'\.toast-body \.timer')
        self.assertRegex(CSS, r'\.toast-body\.warning')
        self.assertRegex(CSS, r'prefers-reduced-motion[^{]*\{[^}]*\.toast-body')

    def test_module_warning_is_not_cut_short(self):
        long = '⚠ ' + 'x' * 400
        self.assertEqual(ui.last_meaningful_line(long, 600), long)


class ExtraLoraTests(unittest.TestCase):
    def test_picks_include_extras_in_order(self):
        slots, picks = app._lora_picks('a', 1, '(none)', 1, 'c', 0.5, '', 1,
                                       extras=('e5', 0.7, '(none)', 1, 'e7', '2'))
        self.assertEqual(slots, [0, 2, 4, 6])
        self.assertEqual(picks, [('a', 1.0), ('c', 0.5), ('e5', 0.7), ('e7', 2.0)])

    def test_add_and_remove_rows(self):
        n, add_u, rm_u, *rows = app.add_lora_row(0)
        self.assertEqual(n, 1)
        self.assertTrue(rows[0]['visible'])
        self.assertFalse(rows[1]['visible'])
        self.assertTrue(rm_u['visible'])
        n, add_u, *_ = app.add_lora_row(app.LORA_EXTRA_SLOTS)
        self.assertEqual(n, app.LORA_EXTRA_SLOTS)
        self.assertFalse(add_u['visible'])                      # cannot add beyond 12
        res = app.remove_lora_row(2)
        self.assertEqual(res[0], 1)
        clears = res[3 + app.LORA_EXTRA_SLOTS:]
        self.assertEqual(clears[2]['value'], '(none)')          # the removed row (index 1) is cleared
        self.assertEqual(clears[3]['value'], 1.0)

    def test_twelve_slots(self):
        self.assertEqual(app.LORA_BASE_SLOTS + app.LORA_EXTRA_SLOTS, 12)


class VersionAndI18nTests(unittest.TestCase):
    def test_version_bumped(self):
        root = Path(__file__).resolve().parent.parent.parent
        self.assertIn(f'## {dialogs.APP_VERSION}', (root / 'CHANGELOG.md').read_text(encoding='utf-8'))
        self.assertIn(f'Releases-v{dialogs.APP_VERSION}', (root / 'README.md').read_text(encoding='utf-8'))

    def test_new_strings_are_translated(self):
        rows = {ln.split(' ¦ ')[0]: ln.split(' ¦ ') for ln in
                (Path(i18n.__file__).parent / 'i18n_data.txt').read_text(encoding='utf-8').splitlines() if ' ¦ ' in ln}
        for key in ('Generator', 'Gallery', '↻ Refresh', 'Picture details', 'Use these settings in the Generator',
                    '+ Add another LoRA', 'Remove last'):
            self.assertIn(key, rows)
            self.assertEqual(len(rows[key]), 11)


class AppWiringTests(unittest.TestCase):
    def test_generate_tab_has_generator_and_gallery_subtabs(self):
        demo = app.build_app()
        labels = [getattr(b, 'label', None) for b in demo.blocks.values()]
        self.assertIn('Generator', labels)
        self.assertIn('Gallery', labels)


if __name__ == '__main__':
    unittest.main()
