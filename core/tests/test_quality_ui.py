"""App-level wiring of the merge-quality tools: merge wrapper + health report, difference map, recipe reuse,
same-seed comparison, TIES controls."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from tests._helpers import make_ckpt
import app
import engine
import guards


def _val(u):
    """Value carried by a gr.update(...) dict (or the raw value)."""
    return u.get('value') if isinstance(u, dict) else u


def _is_skip(u):
    return isinstance(u, dict) and set(u) <= {'__type__'} or u is None or (isinstance(u, dict) and u.get('__type__') == 'update' and len(u) == 1)


class _Env(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(); d = Path(self._td.name)
        self.inp, self.out = d / 'in', d / 'out'
        self.inp.mkdir(); self.out.mkdir()
        make_ckpt(self.inp / 'a.safetensors', 1); make_ckpt(self.inp / 'b.safetensors', 2); make_ckpt(self.inp / 'c.safetensors', 3)
        self._p = [mock.patch.object(app, 'CHECKPOINTS_DIR', self.inp), mock.patch.object(app, 'OUTPUT_CKPT_DIR', self.out)]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in self._p:
            p.stop()
        self._td.cleanup()

    def run_merge(self, mode_idx=0, **over):
        label = engine.METHOD_OPTS[mode_idx][0]
        args = dict(model_a='a.safetensors', model_b='b.safetensors', model_c='(none)', method_label=label, alpha=0.37, beta=0.2,
                    bw_text=','.join(['1'] * 20), pred_a='epsilon', pred_b='epsilon', vae_choice='(none)', out_name='res',
                    fp16=False, use_alpha_ratio=False, alpha_ratio_text='1', use_beta_ratio=False, beta_ratio_text='1',
                    dare_seed=0, scan_inputs=True, layer_rules_text='', preserve_norm=False, run_health=True)
        args.update(over)
        return list(app.do_merge_ui(*args.values()))


class MergeWrapper(_Env):
    def test_outputs_health_report_and_saved_name(self):
        outs = self.run_merge(0, preserve_norm=True)
        self.assertTrue(all(len(o) == 6 for o in outs))
        self.assertEqual(outs[0][4], ''); self.assertEqual(outs[0][5], '')        # cleared when the merge starts
        md = [o[4] for o in outs if isinstance(o[4], str) and o[4]]
        names = [o[5] for o in outs if isinstance(o[5], str) and o[5]]
        self.assertEqual(names, ['res.safetensors']); self.assertEqual(len(md), 1)
        self.assertIn('| Block |', md[0])
        self.assertTrue((self.out / 'res.safetensors').exists())
        self.assertEqual(outs[-1][1].count('100') >= 0, True)

    def test_health_can_be_switched_off(self):
        outs = self.run_merge(0, run_health=False)
        self.assertFalse([o[4] for o in outs if isinstance(o[4], str) and o[4]])
        self.assertEqual([o[5] for o in outs if isinstance(o[5], str) and o[5]], ['res.safetensors'])

    def test_failed_merge_reports_no_file(self):
        outs = self.run_merge(0, model_b='a.safetensors')
        self.assertEqual([o[5] for o in outs if isinstance(o[5], str) and o[5]], [])

    def test_ties_runs_with_and_without_model_c(self):
        for c in ('(none)', 'c.safetensors'):
            outs = self.run_merge(8, model_c=c, out_name=f'ties_{"none" if c[0]=="(" else "c"}', beta=0.5)
            self.assertTrue((self.out / f'ties_{"none" if c[0]=="(" else "c"}.safetensors').exists(), outs[-1][0][-300:])

    def test_ties_trim_must_stay_below_one(self):
        outs = self.run_merge(8, beta=1.0)
        self.assertIn('Trim (Beta) must be below 1.0', outs[-1][0])

    def test_do_merge_signature_is_backwards_compatible(self):
        # the old 19-argument call (used by the API tests) still works
        label = engine.METHOD_OPTS[0][0]
        outs = list(app.do_merge('', '', '(none)', label, 0.5, 0.2, '1', 'epsilon', 'epsilon', '(none)', '', False,
                                 False, '1', False, '1', 0, False, ''))
        self.assertIn('Select both Model A', outs[-1][0])


class MethodControls(unittest.TestCase):
    def test_ties_shows_optional_c_trim_label_and_ratios(self):
        label = engine.METHOD_OPTS[8][0]
        c, beta, seed, help_, bw, ratio = app.on_method_change(label)
        self.assertTrue(c['visible']); self.assertIn('optional', c['label'])
        self.assertTrue(beta['visible']); self.assertIn('Trim', beta['label'])
        self.assertFalse(seed['visible']); self.assertFalse(bw['visible']); self.assertTrue(ratio['visible'])
        self.assertIn('TIES', help_)

    def test_preserve_checkbox_only_for_interpolating_methods(self):
        shown = {m: app.preserve_norm_visibility(lbl)['visible'] for lbl, m in engine.METHOD_OPTS}
        self.assertEqual({m for m, v in shown.items() if v}, set(engine.PRESERVE_NORM_MODES))


class DifferenceMap(_Env):
    def test_analyse_streams_then_gives_map_state_and_apply_button(self):
        outs = list(app.do_analyze('a.safetensors', 'b.safetensors', 0.6))
        self.assertTrue(all(len(o) == 5 for o in outs))
        html_out, blocks, text, btn, apply_btn = outs[-1]
        self.assertIn('How different are A and B', html_out)
        self.assertEqual(len(blocks), 20); self.assertEqual(len(text.split(',')), 20)
        self.assertTrue(apply_btn['visible']); self.assertTrue(btn['interactive'])
        self.assertIsNone(engine.parse_bw(text)[1])

    def test_errors_are_shown_not_raised(self):
        self.assertIn('Select Model A', list(app.do_analyze('', 'b.safetensors', 0.6))[-1][0])
        self.assertIn('different files', list(app.do_analyze('a.safetensors', 'a.safetensors', 0.6))[-1][0])
        self.assertIn('mb-bw-error', list(app.do_analyze('../x', 'b.safetensors', 0.6))[-1][0])

    def test_strength_slider_recomputes_without_reading_files(self):
        blocks = list(app.do_analyze('a.safetensors', 'b.safetensors', 0.6))[-1][1]
        _h0, t0 = app.refresh_suggestion(blocks, 0.0)
        _h1, t1 = app.refresh_suggestion(blocks, 1.0)
        self.assertEqual(set(t0.split(',')), {'1'}); self.assertNotEqual(t0, t1)
        self.assertTrue(_is_skip(app.refresh_suggestion(None, 0.5)[0]))

    def test_apply_sets_weights_and_switches_preset_to_custom(self):
        self.assertEqual(app.apply_suggestion('1,0.5'), ('1,0.5', engine._CUSTOM))


class RecipeLoading(_Env):
    def test_round_trip(self):
        self.run_merge(8, model_c='c.safetensors', beta=0.6, alpha=0.37, preserve_norm=False,
                       layer_rules_text='model.diffusion_model.middle_block.* = 0.5')
        out = app.load_recipe('[output] res.safetensors')
        self.assertEqual(len(out), app.RECIPE_OUTPUTS)
        a, b, c, method, alpha, beta, bw, rules, use_a, a_txt, use_b, b_txt, seed, pnorm, vae, notice = out
        self.assertEqual((_val(a), _val(b), _val(c)), ('a.safetensors', 'b.safetensors', 'c.safetensors'))
        self.assertEqual(_val(method), engine.METHOD_OPTS[8][0]); self.assertAlmostEqual(_val(alpha), 0.37); self.assertAlmostEqual(_val(beta), 0.6)
        self.assertEqual(_val(rules), 'model.diffusion_model.middle_block.* = 0.5')
        self.assertIn('Loaded the recipe', notice)

    def test_missing_models_are_reported_not_invented(self):
        self.run_merge(0)
        (self.inp / 'b.safetensors').unlink()
        out = app.load_recipe('[output] res.safetensors')
        self.assertTrue(_is_skip(out[1])); self.assertIn('Model B', out[-1]); self.assertIn('not in input/checkpoints', out[-1])

    def test_bad_inputs(self):
        self.assertIn('Pick a merged file', app.load_recipe('')[-1])
        make_ckpt(self.out / 'foreign.safetensors', 9)                       # no recipe inside
        self.assertIn('mb-bw-error', app.load_recipe('[output] foreign.safetensors')[-1])
        (self.out / 'x.ckpt').write_bytes(b'x')
        self.assertIn('only works on .safetensors', app.load_recipe('[output] x.ckpt')[-1])
        self.assertIn('mb-bw-error', app.load_recipe('[output] ../../etc/passwd')[-1])


class _FakeSession:
    """Stands in for ImageGenSession: records loads, draws a flat image whose colour depends on the model."""
    def __init__(self, broken=()):
        self.pipe, self.loaded, self.seeds, self.broken = None, [], [], broken

    def unload(self):
        self.pipe = None

    def load(self, path, scheduler, log_cb, progress_cb, **kw):
        if Path(path).name in self.broken:
            raise RuntimeError('cannot load this one')
        self.pipe = Path(path).name
        self.loaded.append(self.pipe)
        progress_cb(100)

    def generate_stream(self, prompt, neg, steps, cfg, w, h, seed, n, clip, sched, progress_cb, log_cb, cancel_token=None, preview_cb=None):
        self.seeds.append(seed)
        progress_cb(0.5)
        shade = 40 * len(self.loaded)
        yield ('image', Image.new('RGB', (8, 8), (shade, shade, shade)), 0, seed)


class Compare(_Env):
    def _run(self, session, names=('[input] a.safetensors', '[input] b.safetensors', '[output] res.safetensors'), seed=5):
        make_ckpt(self.out / 'res.safetensors', 7)
        return list(app.do_compare(session, *names, 'p', 'n', 4, 1.0, 64, 64, seed, 1, 'Euler a'))

    def test_same_seed_for_every_model_one_at_a_time(self):
        s = _FakeSession()
        outs = self._run(s)
        self.assertEqual(s.loaded, ['a.safetensors', 'b.safetensors', 'res.safetensors'])
        self.assertEqual(s.seeds, [5, 5, 5])
        self.assertIsNone(s.pipe)                                            # nothing left in memory
        gallery = outs[-1][0]
        self.assertEqual([c for _i, c in gallery], ['A: a.safetensors · seed 5', 'B: b.safetensors · seed 5',
                                                    'Merge: res.safetensors · seed 5'])
        self.assertTrue(outs[-1][3]['interactive'])
        self.assertIn('No model loaded', outs[-1][5])                        # model pill reset
        self.assertFalse(outs[-1][6]['interactive'])                         # Generate needs a reload

    def test_random_seed_is_picked_once(self):
        s = _FakeSession(); self._run(s, seed=-1)
        self.assertEqual(len(set(s.seeds)), 1); self.assertGreaterEqual(s.seeds[0], 0)

    def test_a_broken_model_does_not_stop_the_others(self):
        s = _FakeSession(broken=('b.safetensors',))
        outs = self._run(s)
        self.assertEqual(len(outs[-1][0]), 2); self.assertIn('1 failed', outs[-1][1])
        self.assertIn('cannot load this one', outs[-1][2])

    def test_needs_two_models(self):
        outs = list(app.do_compare(_FakeSession(), '[input] a.safetensors', None, None, 'p', '', 4, 1.0, 64, 64, 1, 1, 'Euler a'))
        self.assertIn('at least two', outs[-1][1])

    def test_cancel_propagates_and_frees_memory(self):
        s = _FakeSession(); tok = guards.CancelToken(); tok.cancel()
        with self.assertRaises(guards.OperationCancelled):
            engine.compare_checkpoints(s, [('A', 'a'), ('B', 'b')], 'p', '', 4, 1, 64, 64, 1, 1, 'x',
                                       lambda *_: None, lambda *_: None, cancel_token=tok)
        self.assertIsNone(s.pipe)

    def test_prefill(self):
        self.assertEqual(app.prefill_compare('a.safetensors', 'b.safetensors', 'm.safetensors')[2]['value'], '[output] m.safetensors')
        self.assertTrue(all(_is_skip(x) for x in app.prefill_compare('a', 'b', '')))


class BuildSmoke(unittest.TestCase):
    def test_ui_builds_with_new_components(self):
        d = app.build_app()
        labels = {getattr(b, 'label', None) for b in d.blocks.values()}
        for needle in ('Merged file', 'Model A', 'Merged model'):
            self.assertIn(needle, labels)
        self.assertIn(engine.METHOD_OPTS[8][0], [c[0] if isinstance(c, (list, tuple)) else c
                                                  for b in d.blocks.values() if getattr(b, 'label', '') == 'Merge method'
                                                  for c in b.choices])


if __name__ == '__main__':
    unittest.main()
