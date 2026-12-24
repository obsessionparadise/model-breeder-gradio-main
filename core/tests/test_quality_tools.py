"""Merge-quality tools: preserve weight strength, TIES, difference map, health report, recipe reuse, FP16-VAE advice."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests._helpers import make_ckpt, noop, T
import engine
import guards

MID = 'model.diffusion_model.middle_block.1.weight'
INP = 'model.diffusion_model.input_blocks.1.0.weight'
OUT3 = 'model.diffusion_model.output_blocks.3.1.weight'
BW1 = [1.0] * 20


def _load(p):
    with safe_open(str(p), 'pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _meta(p):
    with safe_open(str(p), 'pt') as f:
        return f.metadata()


class PureFunctions(unittest.TestCase):
    def test_ties_single_vector_is_a_trimmed_add_difference(self):
        ta = torch.zeros(10)
        tb = torch.tensor([5., 1., 4., 0.5, 3., 0.1, 2., 0.2, 6., 0.3])
        full = engine.ties_merge(ta, tb, None, 1.0, 0.0)
        self.assertTrue(torch.equal(full, tb))                          # no trim = plain add difference
        trimmed = engine.ties_merge(ta, tb, None, 1.0, 0.5)             # drop the 5 smallest
        self.assertEqual(int((trimmed != 0).sum()), 5); self.assertTrue(torch.equal(trimmed[tb >= 3], tb[tb >= 3]))
        half = engine.ties_merge(ta, tb, None, 0.5, 0.0)
        self.assertTrue(torch.allclose(half, tb * 0.5))

    def test_ties_sign_election_drops_the_disagreeing_change(self):
        ta = torch.zeros(4)
        tb = torch.tensor([+4., +1., +2., 0.])
        tc = torch.tensor([+2., -3., -1., 5.])
        # element 0 agree (+4,+2) -> mean 3 ; element 1: sum=-2 so sign -, only tc counts -> -3 ;
        # element 2: sum=+1 so sign +, only tb counts -> 2 ; element 3: only tc is non-zero -> 5
        out = engine.ties_merge(ta, tb, tc, 1.0, 0.0)
        self.assertTrue(torch.allclose(out, torch.tensor([3., -3., 2., 5.])))

    def test_preserve_norm_restores_the_shrunk_blend(self):
        a = torch.tensor([[1., 0.], [0., 1.]]); b = torch.tensor([[0., 1.], [1., 0.]])
        blend = a * 0.5 + b * 0.5
        na, nb = float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b))
        fixed, f = engine.preserve_norm(blend, [(0.5, na), (0.5, nb)])
        self.assertGreater(f, 1.0)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(fixed)), 0.5 * na + 0.5 * nb, places=4)

    def test_preserve_norm_leaves_vectors_extrapolation_and_cancelling_blends_alone_or_capped(self):
        v = torch.ones(5)
        self.assertEqual(engine.preserve_norm(v * 0.5, [(0.5, 1.0), (0.5, 1.0)])[1], 1.0)          # 1-D
        m = torch.ones(2, 2)
        self.assertEqual(engine.preserve_norm(m, [(1.5, 1.0), (-0.5, 1.0)])[1], 1.0)                # extrapolation
        self.assertEqual(engine.preserve_norm(m, [(0.4, 1.0), (0.4, 1.0)])[1], 1.0)                 # weights != 1
        tiny = torch.full((2, 2), 1e-3)
        _t, f = engine.preserve_norm(tiny, [(0.5, 100.0), (0.5, 100.0)])
        self.assertEqual(f, engine.PRESERVE_NORM_MAX_SCALE)                                         # capped
        self.assertEqual(engine.preserve_norm(torch.zeros(2, 2), [(1.0, 5.0)])[1], 1.0)             # zero tensor

    def test_fp16_vae_advice(self):
        self.assertIn('FP16', engine.fp16_vae_advice('sdxl', True, None))
        self.assertIsNone(engine.fp16_vae_advice('sdxl', True, 'vae.safetensors'))
        self.assertIsNone(engine.fp16_vae_advice('sdxl', False, None))
        self.assertIsNone(engine.fp16_vae_advice('sd15', True, None))

    def test_suggest_block_weights(self):
        blocks = [None] * 20
        blocks[1] = {'name': 'IN00', 'rel': 0.1, 'cos': 0.99, 'tensors': 3}
        blocks[10] = {'name': 'MID00', 'rel': 0.5, 'cos': 0.6, 'tensors': 3}
        blocks[15] = {'name': 'OUT04', 'rel': 1.0, 'cos': 0.1, 'tensors': 3}
        w = engine.suggest_block_weights(blocks, strength=0.6)
        self.assertEqual(len(w), 20)
        self.assertEqual(w[1], 1.0)                                   # most similar -> full strength
        self.assertAlmostEqual(w[15], 0.4)                            # most conflicting -> 1 - strength
        self.assertTrue(w[15] < w[10] < w[1])
        self.assertEqual([w[i] for i in (0, 2, 19)], [1.0, 1.0, 1.0])  # no data -> untouched
        self.assertTrue(all(0.25 <= x <= 1.0 for x in w))
        self.assertEqual(engine.suggest_block_weights([None] * 20), [1.0] * 20)
        self.assertEqual(engine.suggest_block_weights(blocks, strength=0.0), [1.0] * 20)


class _Dir(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(); self.d = Path(self._td.name)
        self.a, self.b, self.c = (self.d / f'{n}.safetensors' for n in 'abc')
        self.sa, self.sb, self.sc = make_ckpt(self.a, 1), make_ckpt(self.b, 2), make_ckpt(self.c, 3)

    def tearDown(self):
        self._td.cleanup()

    def merge(self, mode, name='out', logs=None, **kw):
        out = self.d / f'{name}.safetensors'
        args = dict(alpha=0.5, beta=0.0, fp16=False, vae_path=None, bw_vec=BW1, base_pred='epsilon', merge_pred='epsilon')
        args.update(kw)
        pc = args.pop('pc', None)
        engine.merge_checkpoints(self.a, self.b, pc, args.pop('alpha'), mode, out, args.pop('fp16'), args.pop('vae_path'),
                                 args.pop('bw_vec'), noop, (logs.append if logs is not None else noop), **args)
        return out


class MergeIntegration(_Dir):
    def test_preserve_norm_off_by_default_and_matches_plain_blend(self):
        out = _load(self.merge(0))
        exp = self.sa[MID].float() * 0.5 + self.sb[MID].float() * 0.5
        self.assertTrue(torch.allclose(out[MID], exp, atol=1e-2))
        self.assertNotIn('preserve_norm', _meta(self.d / 'out.safetensors'))

    def test_preserve_norm_raises_magnitude_to_the_blend_of_sources(self):
        base = _load(self.merge(0, 'plain'))
        logs = []
        kept = _load(self.merge(0, 'kept', logs=logs, preserve_norm_opt=True))
        for k in (MID, INP, OUT3):
            na = float(torch.linalg.vector_norm(self.sa[k].float())); nb = float(torch.linalg.vector_norm(self.sb[k].float()))
            n_plain = float(torch.linalg.vector_norm(base[k].float())); n_kept = float(torch.linalg.vector_norm(kept[k].float()))
            self.assertGreaterEqual(n_kept, n_plain - 1e-4, k)
            self.assertLessEqual(n_kept, 0.5 * na + 0.5 * nb + 1e-3, k)
        self.assertTrue(any('Preserve weight strength: ON' in l for l in logs))
        self.assertEqual(_meta(self.d / 'kept.safetensors')['preserve_norm'], 'true')
        # 1-D tensors and non-matching categories untouched; ints preserved
        self.assertTrue(torch.equal(kept[T + 'embeddings.position_ids'], self.sa[T + 'embeddings.position_ids']))

    def test_preserve_norm_is_ignored_by_modes_that_do_not_use_it(self):
        logs = []
        self.merge(3, logs=logs, preserve_norm_opt=True)
        self.assertTrue(any('not used by SLERP' in l for l in logs))
        self.assertNotIn('preserve_norm', _meta(self.d / 'out.safetensors'))

    def test_ties_mode_end_to_end(self):
        out = _load(self.merge(8, pc=self.c, alpha=1.0, beta=0.0))
        ta, tb, tc = (x[MID].float() for x in (self.sa, self.sb, self.sc))
        exp = engine.ties_merge(ta, tb, tc, 1.0, 0.0)
        self.assertTrue(torch.allclose(out[MID], exp, atol=2e-2))
        meta = _meta(self.d / 'out.safetensors')
        self.assertEqual(meta['merge_mode'], 'TIES'); self.assertIn('ties_trim', meta)

    def test_ties_without_model_c_and_layer_rule_zero_keeps_a(self):
        out = _load(self.merge(8, alpha=1.0, beta=0.5, layer_rules=[(MID, 0.0)]))
        self.assertTrue(torch.allclose(out[MID], self.sa[MID].float(), atol=1e-3))      # rule 0 -> untouched A
        self.assertFalse(torch.allclose(out[INP], self.sa[INP].float(), atol=1e-3))     # others merged

    def test_alpha_is_recorded_for_recipe_reuse(self):
        self.merge(0, alpha=0.37)
        self.assertEqual(_meta(self.d / 'out.safetensors')['alpha'], '0.3700')

    def test_sdxl_fp16_warning_is_logged(self):
        # make A and B look like SDXL (a 'conditioner' key within the first header keys)
        for p, seed in ((self.a, 1), (self.b, 2)):
            sd = make_ckpt(p, seed)
            sd['conditioner.embedders.0.w'] = torch.ones(2, 2)
            save_file(sd, str(p))
        logs = []
        self.merge(0, logs=logs, fp16=True)
        self.assertTrue(any('FP16-safe SDXL VAE' in l for l in logs))


class AnalysisAndHealth(_Dir):
    def test_identical_models_have_zero_difference_and_conflicts_show_up(self):
        sd = _load(self.b)
        sd[OUT3] = -self.sa[OUT3].float().to(torch.float16)           # exactly opposite in one block
        sd[MID] = self.sa[MID]                                         # identical in another
        save_file(sd, str(self.b))
        logs = []
        r = engine.analyze_difference(self.a, self.b, noop, logs.append)
        blocks = r['blocks']
        mid, out3 = blocks[10], blocks[11 + 3]
        self.assertAlmostEqual(mid['rel'], 0.0, places=5); self.assertAlmostEqual(mid['cos'], 1.0, places=4)
        self.assertAlmostEqual(out3['cos'], -1.0, places=3); self.assertAlmostEqual(out3['rel'], 2.0, places=2)
        w = engine.suggest_block_weights(blocks)
        self.assertEqual(w[10], 1.0); self.assertLess(w[14], w[10])
        self.assertIsNone(blocks[19])                                  # block absent in these tiny models
        self.assertEqual(len(blocks), 20)

    def test_difference_is_cancellable(self):
        tok = guards.CancelToken(); tok.cancel()
        with self.assertRaises(guards.OperationCancelled):
            engine.analyze_difference(self.a, self.b, noop, noop, cancel_token=tok)

    def test_health_is_clean_for_a_normal_light_merge_and_flags_a_collapse(self):
        ok = self.merge(0, 'ok', alpha=0.2)
        rep = engine.health_report(ok, self.a, self.b, noop, noop)
        self.assertTrue(rep['rows']); self.assertEqual(rep['zeroed'], [])
        self.assertNotIn('bad', {r['status'] for r in rep['rows']})
        # a "merge" whose weights collapsed to ~0 in one block
        sd = _load(ok); sd[MID] = sd[MID] * 0.05
        bad = self.d / 'bad.safetensors'; save_file(sd, str(bad))
        rep2 = engine.health_report(bad, self.a, self.b, noop, noop)
        self.assertEqual({r['block']: r['status'] for r in rep2['rows']}['MID00'], 'bad')
        self.assertGreaterEqual(rep2['flagged'], 1)
        self.assertIn('MID00', engine.format_health_markdown(rep2))

    def test_health_detects_zeroed_tensors(self):
        ok = self.merge(0, 'ok2')
        sd = _load(ok); sd[INP] = torch.zeros_like(sd[INP]); save_file(sd, str(self.d / 'z.safetensors'))
        rep = engine.health_report(self.d / 'z.safetensors', self.a, self.b, noop, noop)
        self.assertEqual(rep['zeroed'], [INP])
        self.assertIn('all zeros', engine.format_health_markdown(rep))


class RecipeReuse(_Dir):
    def test_round_trip_from_a_real_merge(self):
        rules = [(MID, 0.5), (INP, 0.0)]
        bw = [1.0, 0.9] + [0.8] * 18
        self.merge(8, 'r', pc=self.c, alpha=0.37, beta=0.6, bw_vec=bw, layer_rules=rules,
                   alpha_ratio_vec=[0.1 * (i % 5) for i in range(20)], dare_seed=7, preserve_norm_opt=True)
        rec = engine.recipe_from_metadata(_meta(self.d / 'r.safetensors'))
        self.assertEqual(rec['method_label'], 'TIES  (trim + sign election, A = base)')
        self.assertAlmostEqual(rec['alpha'], 0.37); self.assertAlmostEqual(rec['beta'], 0.6)
        self.assertEqual([float(x) for x in rec['bw_text'].split(',')][:3], [1.0, 0.9, 0.8])
        self.assertEqual(rec['layer_rules_text'].splitlines()[0], f'{MID} = 0.5')
        self.assertTrue(rec['use_alpha_ratio']); self.assertEqual(len(rec['alpha_ratio_text'].split(',')), 20)
        self.assertEqual((rec['model_a'], rec['model_b'], rec['model_c']), ('a.safetensors', 'b.safetensors', 'c.safetensors'))
        # the loaded rules/weights must be accepted by the real parsers
        self.assertIsNone(engine.parse_bw(rec['bw_text'])[1]); self.assertIsNone(engine.parse_layer_rules(rec['layer_rules_text'])[1])

    def test_old_files_foreign_files_and_hostile_metadata(self):
        self.assertIn('not made by the checkpoint merger', engine.recipe_from_metadata({'tool': 'x'})['notes'][0])
        self.assertIn('notes', engine.recipe_from_metadata(None))
        rec = engine.recipe_from_metadata({
            'tool': 'Checkpoint x Checkpoint Merger', 'merge_mode': 'Weighted Sum',
            'block_weights_json': json.dumps([1] * 19), 'alpha': 'nan', 'beta': '7',
            'layer_rules_json': '[[1, 2]]', 'dare_seed': 'x', 'checkpoint_a': '../../etc/passwd',
            'checkpoint_b': 'ok.safetensors', 'vae_baked': 'C:\\evil\\v.safetensors'})
        self.assertNotIn('bw_text', rec); self.assertNotIn('alpha', rec); self.assertNotIn('beta', rec)
        self.assertNotIn('model_a', rec); self.assertNotIn('vae', rec); self.assertEqual(rec['model_b'], 'ok.safetensors')
        self.assertNotIn('layer_rules_text', rec)
        self.assertTrue(any('older version' in n for n in rec['notes']))


if __name__ == '__main__':
    unittest.main()
