"""Block-weight presets and the live resource monitor."""
import unittest
from unittest import mock

import torch

import engine
import guards
import ui_parts


class BlockWeightPresets(unittest.TestCase):
    def _all(self):
        return [('ckpt', engine.CKPT_RECIPES), ('lora', engine.LORA_RECIPES)]

    def test_every_preset_is_20_finite_values_that_parse(self):
        for kind, recipes in self._all():
            for name, text in recipes.items():
                vec, err = engine.parse_bw(text)
                self.assertIsNone(err, f'{kind}: {name}: {err}')
                self.assertEqual(len(vec), 20, f'{kind}: {name}')
                guards.require_finite(vec, name)
                guards.sanity_check_block_weights(vec)

    def test_custom_is_last_and_labels_are_unique(self):
        for kind, recipes in self._all():
            names = list(recipes)
            self.assertEqual(names[-1], engine._CUSTOM)
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len({v for k, v in recipes.items() if k != engine._CUSTOM}), len(names) - 1,
                             f'{kind}: two presets are identical')

    def test_more_presets_than_before(self):
        self.assertGreaterEqual(len(engine.CKPT_RECIPES), 15)
        self.assertGreaterEqual(len(engine.LORA_RECIPES), 14)

    def test_original_presets_unchanged(self):
        r = engine.CKPT_RECIPES
        self.assertEqual(r['Style Preserve (A keeps output blocks 4-8)'], '1,' * 14 + '1,0,0,0,0,0')
        self.assertEqual(r['UNet Only (keep A text encoder)'], '0,' + ','.join(['1'] * 19))
        self.assertEqual(engine.LORA_RECIPES['Style Overlay (OUT04-OUT08 only)'], ','.join(['0'] * 15 + ['1'] * 5))

    def test_block_positions(self):
        def v(name, recipes=engine.CKPT_RECIPES):
            return [float(x) for x in recipes[name].split(',')]
        d = v('Details from B (output blocks only, keep A text + structure)')
        self.assertEqual(d[:11], [0.0] * 11); self.assertEqual(d[11:], [1.0] * 9)
        s = v('Structure from B (input + middle only, keep A output blocks)')
        self.assertEqual(s[0], 0.0); self.assertEqual(s[1:11], [1.0] * 10); self.assertEqual(s[11:], [0.0] * 9)
        deep = v('Deep Layers Only (IN06-OUT02, composition core)')
        self.assertEqual([i for i, x in enumerate(deep) if x], [7, 8, 9, 10, 11, 12, 13])
        up = v('Gradient A to B (more B toward the output)')
        self.assertEqual(up[1:], sorted(up[1:])); self.assertEqual(up[-1], 1.0)
        down = v('Gradient B to A (more A toward the output)')
        self.assertEqual(down[1:], sorted(down[1:], reverse=True))
        bell = v('Bell Curve (strongest in the middle)')
        self.assertEqual(max(bell), bell[10]); self.assertEqual(bell[1:10], bell[11:][::-1])   # symmetric

    def test_custom_choice_keeps_user_text(self):
        import app
        self.assertEqual(app.merge_ui_recipe_change(engine._CUSTOM).__class__.__name__, 'dict')   # gr.skip()
        self.assertEqual(app.lora_ui_recipe_change(engine._CUSTOM).__class__.__name__, 'dict')
        self.assertEqual(app.merge_ui_recipe_change('Light Touch (25% of B everywhere)'),
                         engine.CKPT_RECIPES['Light Touch (25% of B everywhere)'])


class LiveMonitor(unittest.TestCase):
    def setUp(self):
        guards._SMI.update(t=-100.0, val=None)

    tearDown = setUp

    def _smi(self, out):
        return mock.patch.object(guards.subprocess, 'run', return_value=mock.Mock(returncode=0, stdout=out))

    def test_smi_cache_is_about_one_second_and_shared(self):
        self.assertLessEqual(guards.SMI_CACHE_SECONDS, 1.0)
        with mock.patch.object(torch.cuda, 'is_initialized', return_value=False), \
             mock.patch.object(guards.shutil, 'which', return_value='nvidia-smi'), \
             self._smi('GPU X, 100, 200, 37\n') as run:
            guards.gpu_status(); guards.gpu_status(); guards.gpu_status()
        self.assertEqual(run.call_count, 1)

    def test_utilisation_parsed_and_tolerates_na_or_missing(self):
        for out, want in (('G, 100, 200, 37\n', 37), ('G, 100, 200, [N/A]\n', None), ('G, 100, 200\n', None),
                          ('G, 100, 200, 250\n', 100)):
            guards._SMI.update(t=-100.0, val=None)
            with mock.patch.object(torch.cuda, 'is_initialized', return_value=False), \
                 mock.patch.object(guards.shutil, 'which', return_value='nvidia-smi'), self._smi(out):
                self.assertEqual(guards.gpu_status()['util'], want, out)

    def test_chips_show_cpu_and_gpu_load(self):
        with mock.patch.object(guards, 'cpu_percent', return_value=42.0), \
             mock.patch.object(guards, 'gpu_status', return_value={'name': 'G', 'free': 5e9, 'total': 8e9, 'util': 63}):
            html = ui_parts.status_chips_html()
        self.assertIn('CPU 42%', html); self.assertIn('GPU 63%', html)

    def test_chips_without_gpu_or_psutil_do_not_break(self):
        with mock.patch.object(guards, 'cpu_percent', return_value=None), \
             mock.patch.object(guards, 'gpu_status', return_value=None):
            html = ui_parts.status_chips_html()
        self.assertIn('CPU mode', html); self.assertNotIn('GPU ', html.replace('GPU detected', ''))

    def test_cpu_percent_is_a_number_or_none(self):
        v = guards.cpu_percent()
        self.assertTrue(v is None or 0.0 <= v <= 100.0)


class TimerWiring(unittest.TestCase):
    def test_timer_is_one_second_and_not_queued(self):
        with open('app.py', encoding='utf-8') as f:
            src = f.read()
        self.assertRegex(src, r'gr\.Timer\(1\)')
        self.assertIn('queue=False', src[src.index('status_timer.tick'):][:400])


if __name__ == '__main__':
    unittest.main()
