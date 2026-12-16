"""App-level wiring of the LoRA quality tools."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

import app
import engine
from tests.test_lora_quality import ATT, OUTB, lora


def _v(u):
    return u.get('value') if isinstance(u, dict) else u


def _skip(u):
    return isinstance(u, dict) and u.get('__type__') == 'update' and len(u) == 1


class Env(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        d = Path(self._td.name)
        self.ck, self.lo, self.out, self.prev = d / 'ck', d / 'lo', d / 'out', d / 'prev'
        for p in (self.ck, self.lo, self.out):
            p.mkdir()
        g = torch.Generator().manual_seed(5)
        ck = {'conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight': torch.randn(8, 8, generator=g),
              ATT: torch.randn(8, 8, generator=g), OUTB: torch.randn(8, 8, generator=g)}
        save_file({k: v.half() for k, v in ck.items()}, str(self.ck / 'base.safetensors'))
        self.up, self.dn = torch.randn(8, 2, generator=g) * .05, torch.randn(2, 8, generator=g) * .05
        save_file(lora(self.up, self.dn, torch.randn(8, 2, generator=g), torch.randn(2, 8, generator=g), alpha=2),
                  str(self.lo / 'x.safetensors'))
        save_file(lora(-self.up, self.dn, alpha=2), str(self.lo / 'y.safetensors'))
        self._p = [mock.patch.object(app, 'CHECKPOINTS_DIR', self.ck), mock.patch.object(app, 'LORAS_DIR', self.lo),
                   mock.patch.object(app, 'OUTPUT_CKPT_DIR', self.out), mock.patch.object(app, 'PREVIEW_DIR', self.prev)]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in self._p:
            p.stop()
        self._td.cleanup()

    def analyse(self, l1='x.safetensors', w1=1.0, l2='(none)', w2=1.0, bw=','.join(['1'] * 20)):
        outs = list(app.do_lora_analyze('base.safetensors', l1, w1, l2, w2, '(none)', 1, '(none)', 1, 1.0, 1.0, bw))
        return outs[-1]


class Analyse(Env):
    def test_report_state_and_prediction(self):
        html, rep, pred, btn = self.analyse()
        self.assertIn('x.safetensors', html)
        self.assertIn('Predicted result', pred)
        self.assertEqual(rep['_key'], ('base.safetensors', ('x.safetensors',)))
        self.assertEqual(btn['value'], 'Analyse LoRAs')

    def test_errors_are_shown(self):
        html, rep, _p, _b = list(app.do_lora_analyze('', '(none)', 1, '(none)', 1, '(none)', 1, '(none)', 1, 1, 1, '1'))[-1]
        self.assertIn('base checkpoint', html)
        self.assertIsNone(rep)
        html2 = list(app.do_lora_analyze('base.safetensors', '(none)', 1, '(none)', 1, '(none)', 1, '(none)', 1, 1, 1, '1'))[-1][0]
        self.assertIn('at least one LoRA', html2)

    def test_stale_selection_detected(self):
        _h, rep, _p, _b = self.analyse()
        out = app.do_lora_predict(rep, 'base.safetensors', 'y.safetensors', 1, '(none)', 1, '(none)', 1, '(none)', 1, 1, 1, ','.join(['1'] * 20))
        self.assertIn('Analyse LoRAs', out)

    def test_prediction_follows_weights(self):
        _h, rep, _p, _b = self.analyse()
        args = lambda w: ('base.safetensors', 'x.safetensors', w, '(none)', 1, '(none)', 1, '(none)', 1, 1.0, 1.0, ','.join(['1'] * 20))
        lo = app.do_lora_predict(rep, *args(0.2))
        hi = app.do_lora_predict(rep, *args(1.5))
        self.assertNotEqual(lo, hi)


class Suggest(Env):
    def test_suggest_returns_valid_vector_and_scales_when_strong(self):
        _h, rep, _p, _b = self.analyse(w1=2.0)           # deliberately loud
        res = app.do_lora_suggest(rep, 'base.safetensors', 'x.safetensors', 2.0, '(none)', 1, '(none)', 1, '(none)', 1,
                                  1.0, 1.0, ','.join(['1'] * 20))
        self.assertEqual(len(res), 8)
        vec, err = engine.parse_bw(res[0])
        self.assertIsNone(err)
        self.assertEqual(res[1], engine._CUSTOM)
        self.assertLessEqual(float(_v(res[2])) if not _skip(res[2]) else 2.0, 2.0)

    def test_suggest_without_analysis(self):
        res = app.do_lora_suggest(None, 'base.safetensors', 'x.safetensors', 1, '(none)', 1, '(none)', 1, '(none)', 1, 1, 1, '1')
        self.assertIn('Analyse LoRAs', res[-1])
        self.assertTrue(_skip(res[0]))

    def test_equalise_needs_two(self):
        _h, rep, _p, _b = self.analyse()
        res = app.do_lora_equalise(rep, 'base.safetensors', 'x.safetensors', 1, '(none)', 1, '(none)', 1, '(none)', 1, 1, 1, ','.join(['1'] * 20))
        self.assertIn('second one', res[-1])

    def test_equalise_two(self):
        _h, rep, _p, _b = self.analyse(l2='y.safetensors')
        res = app.do_lora_equalise(rep, 'base.safetensors', 'x.safetensors', 1, 'y.safetensors', 1, '(none)', 1, '(none)', 1, 1, 1, ','.join(['1'] * 20))
        self.assertFalse(_skip(res[0]))
        self.assertFalse(_skip(res[1]))
        self.assertTrue(_skip(res[2]))


class Bake(Env):
    def bake(self, **kw):
        a = dict(base='base.safetensors', l1='x.safetensors', w1=1.0, l2='(none)', w2=1.0, l3='(none)', w3=1.0, l4='(none)', w4=1.0,
                 unet=1.0, te=1.0, bw=','.join(['1'] * 20), blend=False, blend_bw='', name='res', fp16=False, rules='',
                 resolve=False, check=True)
        a.update(kw)
        return list(app.do_lora_bake_ui(*a.values()))

    def test_bake_check_and_metadata(self):
        outs = self.bake(w1=0.8)
        self.assertTrue(all(len(o) == 5 for o in outs))
        self.assertEqual(outs[0][4], '')
        htmls = [o[4] for o in outs if isinstance(o[4], str) and o[4]]
        self.assertEqual(len(htmls), 1)
        self.assertIn('Bake check', htmls[0])
        meta = engine.read_metadata(self.out / 'res.safetensors')
        self.assertEqual(json.loads(meta['loras_json']), [{'name': 'x.safetensors', 'weight': 0.8}])

    def test_check_can_be_disabled(self):
        outs = self.bake(check=False)
        self.assertFalse([o[4] for o in outs if isinstance(o[4], str) and o[4]])

    def test_resolve_clashes_changes_the_result(self):
        plain = self.bake(name='plain', l2='y.safetensors', resolve=False)
        fixed = self.bake(name='fixed', l2='y.safetensors', resolve=True)
        log = fixed[-1][0]
        self.assertIn('Clash fix', log)
        self.assertNotIn('Clash fix', plain[-1][0])
        with safe_open(str(self.out / 'plain.safetensors'), 'pt') as f1, safe_open(str(self.out / 'fixed.safetensors'), 'pt') as f2:
            self.assertFalse(torch.allclose(f1.get_tensor(ATT), f2.get_tensor(ATT)))
        self.assertIn('lora_clash_fix_json', engine.read_metadata(self.out / 'fixed.safetensors'))

    def test_roundtrip_recipe(self):
        self.bake(w1=0.6, name='rt')
        with mock.patch.object(app, '_resolve_meta_choice', lambda c: self.out / 'rt.safetensors'):
            res = app.load_lora_recipe('[output] rt.safetensors')
        self.assertEqual(len(res), app.LORA_RECIPE_OUTPUTS)
        self.assertEqual(len(app.load_lora_recipe('')), app.LORA_RECIPE_OUTPUTS)
        self.assertEqual(_v(res[0]), 'base.safetensors')
        self.assertEqual(_v(res[1]), 'x.safetensors')
        self.assertEqual(_v(res[5]), 0.6)
        self.assertIn('Loaded the recipe', res[-1])

    def test_recipe_missing_files_named(self):
        self.bake(name='rt2')
        (self.lo / 'x.safetensors').unlink()
        with mock.patch.object(app, '_resolve_meta_choice', lambda c: self.out / 'rt2.safetensors'):
            res = app.load_lora_recipe('[output] rt2.safetensors')
        self.assertIn('not in input/loras', res[-1])


class FakeSession:
    def __init__(self):
        self.loaded = []
        self.cur = None

    def unload(self):
        self.cur = None

    def load(self, path, *a, **k):
        self.cur = path
        self.loaded.append(Path(path).name)
        assert Path(path).exists()

    def generate_stream(self, *a, **k):
        yield 'image', Image.new('RGB', (8, 8), 'red'), 0, a[6]


class Preview(Env):
    def test_multipliers(self):
        self.assertEqual(app.parse_multipliers('0.4, 0.7;1')[0], [0.4, 0.7, 1.0])
        self.assertEqual(app.parse_multipliers('0.4,0.4')[0], [0.4])
        for bad in ('', 'a', '0', '3', '1,2,3,4,5'):
            self.assertIsNone(app.parse_multipliers(bad)[0], bad)

    def run_preview(self, mults='0.5, 1.0', **kw):
        s = FakeSession()
        args = dict(session=s, base='base.safetensors', l1='x.safetensors', w1=1.0, l2='(none)', w2=1.0, l3='(none)', w3=1.0,
                    l4='(none)', w4=1.0, unet=1.0, te=1.0, bw=','.join(['1'] * 20), rules='', mults=mults, prompt='p', neg='',
                    steps=1, cfg=1, w=8, h=8, seed=5, clip=1, sched='x')
        args.update(kw)
        return s, list(app.do_lora_preview(*args.values()))

    def test_makes_one_image_per_stage_and_cleans_up(self):
        s, outs = self.run_preview()
        gallery = outs[-1][0]
        self.assertEqual([c for _i, c in gallery], ['Base (no LoRA) · seed 5', 'LoRA ×0.5 · seed 5', 'LoRA ×1 · seed 5'])
        self.assertEqual(s.loaded[0], 'base.safetensors')
        self.assertEqual(len(s.loaded), 3)
        self.assertEqual(list(self.prev.rglob('*.safetensors')), [])          # temporary files are gone
        self.assertEqual(list(self.out.iterdir()), [])                       # nothing leaks into output/

    def test_bad_input_reported(self):
        _s, outs = self.run_preview(mults='zebra')
        self.assertIn('numbers', outs[-1][1])


if __name__ == '__main__':
    unittest.main()
