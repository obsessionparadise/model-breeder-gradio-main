import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import engine
from tests._helpers import noop

P = 'model.diffusion_model.'
ATT = P + 'input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight'      # block IN03
OUTB = P + 'output_blocks.4.1.transformer_blocks.0.attn1.to_q.weight'    # block OUT04
MOD_IN = 'lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q'
MOD_OUT = 'lora_unet_up_blocks_1_attentions_1_transformer_blocks_0_attn1_to_q'


def lora(up_in, dn_in, up_out=None, dn_out=None, alpha=None):
    d = {f'{MOD_IN}.lora_up.weight': up_in, f'{MOD_IN}.lora_down.weight': dn_in}
    if alpha is not None:
        d[f'{MOD_IN}.alpha'] = torch.tensor(float(alpha))
    if up_out is not None:
        d[f'{MOD_OUT}.lora_up.weight'] = up_out
        d[f'{MOD_OUT}.lora_down.weight'] = dn_out
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        g = torch.Generator().manual_seed(3)
        self.ck = {'conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight': torch.randn(8, 8, generator=g),
                   ATT: torch.randn(8, 8, generator=g), OUTB: torch.randn(8, 8, generator=g)}
        save_file(self.ck, str(self.td / 'base.safetensors'))
        self.g = g

    def save(self, name, d):
        save_file(d, str(self.td / name))
        return self.td / name

    def analyse(self, *names):
        return engine.analyze_loras(self.td / 'base.safetensors', [self.td / n for n in names], noop, noop)


class Impact(Base):
    def test_rel_matches_hand_computation(self):
        up, dn = torch.randn(8, 2, generator=self.g), torch.randn(2, 8, generator=self.g)
        self.save('a.safetensors', lora(up, dn, alpha=2))
        rep = self.analyse('a.safetensors')
        delta = up @ dn
        want = float(delta.norm() / self.ck[ATT].norm())
        blk = rep['loras'][0]['blocks'][engine.blk_idx(ATT)]
        self.assertAlmostEqual(blk['rel'], want, places=5)
        self.assertEqual(rep['loras'][0]['rank_max'], 2)
        self.assertAlmostEqual(rep['loras'][0]['alpha_over_rank'], 1.0)
        self.assertEqual(rep['loras'][0]['kinds']['lora'], 1)

    def test_alpha_scales_impact(self):
        up, dn = torch.randn(8, 4, generator=self.g), torch.randn(4, 8, generator=self.g)
        self.save('a.safetensors', lora(up, dn, alpha=4))
        self.save('h.safetensors', lora(up, dn, alpha=2))
        a, h = self.analyse('a.safetensors', 'h.safetensors')['loras']
        self.assertAlmostEqual(a['rel_total'] / h['rel_total'], 2.0, places=4)

    def test_unmatched_counted(self):
        d = lora(torch.ones(8, 2), torch.ones(2, 8))
        d['lora_unet_nonsense_block.lora_up.weight'] = torch.ones(8, 2)
        d['lora_unet_nonsense_block.lora_down.weight'] = torch.ones(2, 8)
        self.save('a.safetensors', d)
        self.assertEqual(self.analyse('a.safetensors')['loras'][0]['skipped'], 1)


class Prediction(Base):
    def test_prediction_matches_real_bake(self):
        g = self.g
        a = lora(torch.randn(8, 2, generator=g), torch.randn(2, 8, generator=g),
                 torch.randn(8, 2, generator=g), torch.randn(2, 8, generator=g), alpha=2)
        b = lora(torch.randn(8, 2, generator=g), torch.randn(2, 8, generator=g), alpha=2)
        self.save('a.safetensors', a)
        self.save('b.safetensors', b)
        rep = self.analyse('a.safetensors', 'b.safetensors')
        bw = [1.0] * 20
        bw[engine.blk_idx(OUTB)] = 0.5
        pred = engine.predict_bake(rep, [0.8, -0.6], bw, unet_w=0.9)
        out = self.td / 'o.safetensors'
        engine.bake_lora_stage(self.td / 'base.safetensors', [(str(self.td / 'a.safetensors'), 0.8), (str(self.td / 'b.safetensors'), -0.6)],
                               bw, out, False, noop, noop, unet_w=0.9)
        chk = engine.lora_bake_check(self.td / 'base.safetensors', out, noop, noop)
        self.assertAlmostEqual(pred['rel_total'], chk['rel_total'], places=4)
        for bi in (engine.blk_idx(ATT), engine.blk_idx(OUTB)):
            self.assertAlmostEqual(pred['blocks'][bi], chk['blocks'][bi]['rel'], places=4)

    def test_levels_and_advice(self):
        self.assertEqual(engine.lora_level(0.05), 'ok')
        self.assertEqual(engine.lora_level(0.15), 'strong')
        self.assertEqual(engine.lora_level(0.4), 'overcooked')
        self.assertEqual(engine.advise_strength(0.05), 1.0)
        self.assertEqual(engine.lora_level(0.12), 'ok')            # sitting on the line is not nagged about
        self.assertEqual(engine.advise_strength(0.12), 1.0)
        self.assertAlmostEqual(engine.advise_strength(0.24), 0.5)
        self.assertEqual(engine.advise_strength(10.0), 0.2)

    def test_check_flags_saturation(self):
        out = dict(self.ck)
        out[ATT] = torch.full((8, 8), 65504.0)
        save_file({k: v.half() for k, v in out.items()}, str(self.td / 'o.safetensors'))
        chk = engine.lora_bake_check(self.td / 'base.safetensors', self.td / 'o.safetensors', noop, noop)
        self.assertEqual(chk['level'], 'overcooked')
        self.assertGreater(chk['saturated'], 0)
        self.assertIn('damaged', chk['advice'])


class Strength(Base):
    def test_spike_is_tamed_others_untouched(self):
        lora_ = {'blocks': [None] * 20}
        for i in range(1, 12):
            lora_['blocks'][i] = {'rel': 0.02, 'name': engine.BLOCK_NAMES[i]}
        lora_['blocks'][15] = {'rel': 0.08, 'name': 'OUT04'}
        w = engine.suggest_lora_blocks(lora_)
        self.assertEqual(w[15], 0.4)           # 0.032 / 0.08 = 0.4
        self.assertEqual([x for i, x in enumerate(w) if i != 15], [1.0] * 19)

    def test_few_blocks_returns_ones(self):
        self.assertEqual(engine.suggest_lora_blocks({'blocks': [None] * 20}), [1.0] * 20)

    def test_equalize(self):
        rep = {'loras': [{'rel_total': 0.02}, {'rel_total': 0.08}]}
        w = engine.equalize_weights(rep, [1.0, 1.0])
        self.assertAlmostEqual(w[0], 2.0)
        self.assertAlmostEqual(w[1], 0.5)
        self.assertEqual(engine.equalize_weights({'loras': [{'rel_total': 0.1}]}, [0.7]), [0.7])


class Conflicts(Base):
    def test_opposite_loras_clash_and_duck(self):
        up, dn = torch.randn(8, 2, generator=self.g), torch.randn(2, 8, generator=self.g)
        self.save('a.safetensors', lora(up, dn, alpha=2))
        self.save('b.safetensors', lora(-up, dn, alpha=2))         # exactly the opposite change
        rep = self.analyse('a.safetensors', 'b.safetensors')
        pr = rep['pairs'][0]
        self.assertAlmostEqual(pr['cos_total'], -1.0, places=4)
        kinds = [k for k, _t in engine.stack_findings(rep)]
        self.assertIn('clash', kinds)
        duck = engine.suggest_duck(rep, [1.0, 1.0])
        bi = engine.blk_idx(ATT)
        self.assertEqual(sorted([duck[0][bi], duck[1][bi]]), [0.4, 1.0])
        # opposite LoRAs cancel out in the prediction
        self.assertAlmostEqual(engine.predict_bake(rep, [1, 1], [1.0] * 20)['rel_total'], 0.0, places=5)

    def test_same_loras_reinforce(self):
        up, dn = torch.randn(8, 2, generator=self.g), torch.randn(2, 8, generator=self.g)
        self.save('a.safetensors', lora(up, dn, alpha=2))
        self.save('b.safetensors', lora(up, dn, alpha=2))
        rep = self.analyse('a.safetensors', 'b.safetensors')
        self.assertIn('reinforce', [k for k, _t in engine.stack_findings(rep)])

    def test_disjoint_loras_info(self):
        self.save('a.safetensors', lora(torch.ones(8, 2), torch.ones(2, 8)))
        d = {f'{MOD_OUT}.lora_up.weight': torch.ones(8, 2), f'{MOD_OUT}.lora_down.weight': torch.ones(2, 8)}
        self.save('b.safetensors', d)
        rep = self.analyse('a.safetensors', 'b.safetensors')
        self.assertEqual([k for k, _ in engine.stack_findings(rep)], ['info'])

    def test_per_lora_block_multiplier_in_bake(self):
        up, dn = torch.randn(8, 2, generator=self.g), torch.randn(2, 8, generator=self.g)
        self.save('a.safetensors', lora(up, dn, alpha=2))
        mult = [1.0] * 20
        mult[engine.blk_idx(ATT)] = 0.5
        outs = {}
        for tag, ent in (('plain', (str(self.td / 'a.safetensors'), 1.0)), ('duck', (str(self.td / 'a.safetensors'), 1.0, mult))):
            o = self.td / f'{tag}.safetensors'
            engine.bake_lora_stage(self.td / 'base.safetensors', [ent], [1.0] * 20, o, False, noop, noop)
            with safe_open(str(o), 'pt') as f:
                outs[tag] = f.get_tensor(ATT)
        d_plain, d_duck = outs['plain'] - self.ck[ATT], outs['duck'] - self.ck[ATT]
        self.assertTrue(torch.allclose(d_duck, d_plain * 0.5, atol=1e-5))

    def test_bad_multiplier_length_rejected(self):
        self.save('a.safetensors', lora(torch.ones(8, 2), torch.ones(2, 8)))
        with self.assertRaises(ValueError):
            engine.bake_lora_stage(self.td / 'base.safetensors', [(str(self.td / 'a.safetensors'), 1.0, [1.0] * 5)],
                                   [1.0] * 20, self.td / 'o.safetensors', False, noop, noop)


class Recipe(unittest.TestCase):
    META = {'tool': 'Checkpoint + LoRA Merger', 'base_checkpoint': 'base.safetensors',
            'loras_json': json.dumps([{'name': 'x.safetensors', 'weight': 0.8}, {'name': 'y z.safetensors', 'weight': -0.5}]),
            'unet_weight': '0.9000', 'te_weight': '1.1000', 'block_weights_json': json.dumps([1.0] * 19 + [0.5]),
            'layer_rules_json': json.dumps([['*output_blocks*', 0.6]]), 'final_blend_enabled': 'True'}

    def test_roundtrip(self):
        r = engine.lora_recipe_from_metadata(self.META)
        self.assertEqual(r['loras'], [('x.safetensors', 0.8), ('y z.safetensors', -0.5)])
        self.assertEqual((r['unet_w'], r['te_w']), (0.9, 1.1))
        self.assertTrue(r['bw_text'].endswith('0.5'))
        self.assertEqual(r['layer_rules_text'], '*output_blocks* = 0.6')
        self.assertTrue(r['final_blend'])

    def test_old_text_format_and_hostile_values(self):
        m = {'tool': 'Checkpoint + LoRA Merger', 'loras': 'a b.safetensors (weight=0.8000); c.safetensors (weight=9.0000)',
             'unet_weight': 'nan', 'block_weights_json': '[1,2]', 'layer_rules_json': '{oops'}
        r = engine.lora_recipe_from_metadata(m)
        self.assertEqual(r['loras'], [('a b.safetensors', 0.8)])
        self.assertNotIn('unet_w', r)
        self.assertNotIn('bw_text', r)

    def test_foreign_file(self):
        self.assertIn('notes', engine.lora_recipe_from_metadata({'tool': 'something else'}))
        self.assertNotIn('loras', engine.lora_recipe_from_metadata(None))


if __name__ == '__main__':
    unittest.main()
