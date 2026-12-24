"""v2.6: baking LoRAs into Krea 2 / Z-Image / Anima with the real engine, in every common LoRA naming style."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _dit_fixtures as fx
import dit
import engine
from test_dit_merge import ARCHS, load, make, noop


def lora_file(path, entries, style='kohya', alpha=None):
    """entries: [(module name in the checkpoint's own naming, out_features, in_features, rank)]. Returns the exact deltas."""
    g = torch.Generator().manual_seed(7)
    sd, deltas = {}, {}
    for name, out_f, in_f, r in entries:
        down = torch.randn(r, in_f, generator=g) * 0.1
        up = torch.randn(out_f, r, generator=g) * 0.1
        a = float(alpha if alpha is not None else r)
        if style == 'kohya':
            base = 'lora_unet_' + name.replace('.', '_')
            sd[base + '.lora_down.weight'], sd[base + '.lora_up.weight'], sd[base + '.alpha'] = down, up, torch.tensor(a)
        elif style == 'peft':
            base = 'diffusion_model.' + name
            sd[base + '.lora_A.weight'], sd[base + '.lora_B.weight'] = down, up
            a = float(r)                                   # no alpha stored: scale 1
        elif style == 'diffusers':
            base = 'transformer.' + name
            sd[base + '.lora_A.weight'], sd[base + '.lora_B.weight'] = down, up
            a = float(r)
        elif style == 'dot':
            base = 'diffusion_model.' + name
            sd[base + '.lora.down.weight'], sd[base + '.lora.up.weight'], sd[base + '.alpha'] = down, up, torch.tensor(a)
        deltas[name] = (up @ down) * (a / r)
    save_file(sd, str(path))
    return deltas


class _Dir(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def bake(self, loras, bw=None, base='base.safetensors', **kw):
        out = self.d / 'out.safetensors'
        engine.bake_lora_stage(self.d / base, loras, bw or [1.0] * 20, out, False, noop, kw.pop('log', noop), **kw)
        return out


class BakeCorrectness(_Dir):
    def test_every_style_adds_exactly_the_lora_delta(self):
        cases = {'krea2': ('blocks.1.attn.wq', 'blocks.2.mlp.gate'), 'anima': ('blocks.1.self_attn.q_proj', 'blocks.2.mlp.layer1'),
                 'zimage': ('layers.1.attention.out', 'layers.2.feed_forward.w1')}
        for a, mods in cases.items():
            base = make(self.d / 'base.safetensors', a, 1, 'net.' if a == 'anima' else '')
            for style in ('kohya', 'peft', 'diffusers', 'dot'):
                ents = []
                for m in mods:
                    w = base[('net.' if a == 'anima' else '') + m + '.weight']
                    ents.append((m, w.shape[0], w.shape[1], 4))
                if style == 'diffusers':
                    ents = [(dit.to_diffusers_name(a, m), o, i, r) for (m, o, i, r) in ents]
                deltas = lora_file(self.d / 'l.safetensors', ents, style, alpha=2 if style in ('kohya', 'dot') else None)
                M = load(self.bake([(self.d / 'l.safetensors', 0.7)]))
                touched = 0
                for (m, o, i, r), (name, dl) in zip(ents if style != 'diffusers' else [(mm,) + e[1:] for mm, e in zip(mods, ents)], deltas.items()):
                    k = ('net.' if a == 'anima' else '') + m + '.weight'
                    want = (base[k].float() + 0.7 * dl).to(torch.bfloat16)
                    self.assertTrue(torch.allclose(M[k].float(), want.float(), atol=3e-2, rtol=3e-2), (a, style, k))
                    self.assertFalse(torch.equal(M[k], base[k]), (a, style, k))
                    touched += 1
                self.assertEqual(touched, 2)
                for k in base:                                           # everything else is unchanged
                    if not any(k.endswith(m + '.weight') for m in mods):
                        self.assertTrue(torch.equal(M[k], base[k]), (a, style, k))

    def test_zimage_split_lora_changes_only_its_rows_of_the_fused_tensor(self):
        base = make(self.d / 'base.safetensors', 'zimage', 1)
        qkv = base['layers.1.attention.qkv.weight']
        d = qkv.shape[0] // 3
        deltas = lora_file(self.d / 'l.safetensors', [('layers.1.attention.to_k', d, qkv.shape[1], 3)], 'kohya')
        M = load(self.bake([(self.d / 'l.safetensors', 1.0)]))
        got, was = M['layers.1.attention.qkv.weight'].float(), qkv.float()
        self.assertTrue(torch.equal(got[:d], was[:d])); self.assertTrue(torch.equal(got[2 * d:], was[2 * d:]))
        want = (was[d:2 * d] + deltas['layers.1.attention.to_k']).to(torch.bfloat16).float()
        self.assertTrue(torch.allclose(got[d:2 * d], want, atol=3e-2, rtol=3e-2))

    def test_zimage_fused_lora_onto_diffusers_layout(self):
        base = make(self.d / 'base.safetensors', 'zimage', 1, layout='diffusers')
        d, i = base['layers.0.attention.to_q.weight'].shape
        deltas = lora_file(self.d / 'l.safetensors', [('layers.0.attention.qkv', 3 * d, i, 3)], 'kohya')
        M = load(self.bake([(self.d / 'l.safetensors', 1.0)]))
        full = deltas['layers.0.attention.qkv']
        for n, p in enumerate('qkv'):
            k = f'layers.0.attention.to_{p}.weight'
            want = (base[k].float() + full[n * d:(n + 1) * d]).to(torch.bfloat16).float()
            self.assertTrue(torch.allclose(M[k].float(), want, atol=3e-2, rtol=3e-2), k)

    def test_two_loras_add_up(self):
        base = make(self.d / 'base.safetensors', 'krea2', 1)
        w = base['blocks.1.attn.wq.weight']
        d1 = lora_file(self.d / 'l1.safetensors', [('blocks.1.attn.wq', w.shape[0], w.shape[1], 2)], 'kohya')
        d2 = lora_file(self.d / 'l2.safetensors', [('blocks.1.attn.wq', w.shape[0], w.shape[1], 2)], 'peft')
        M = load(self.bake([(self.d / 'l1.safetensors', 0.5), (self.d / 'l2.safetensors', 0.25)]))
        want = (w.float() + 0.5 * d1['blocks.1.attn.wq'] + 0.25 * d2['blocks.1.attn.wq']).to(torch.bfloat16).float()
        self.assertTrue(torch.allclose(M['blocks.1.attn.wq.weight'].float(), want, atol=3e-2, rtol=3e-2))

    def test_block_weights_and_layer_rules_gate_the_change(self):
        base = make(self.d / 'base.safetensors', 'krea2', 1)
        ents = [(f'blocks.{n}.attn.wq', 8 if False else base[f'blocks.{n}.attn.wq.weight'].shape[0], base[f'blocks.{n}.attn.wq.weight'].shape[1], 2) for n in range(4)]
        lora_file(self.d / 'l.safetensors', ents, 'kohya')
        lay = dit.Layout(list(base))
        bw = [1.0] * 20
        s_first, s_last = lay.slot('blocks.0.attn.wq.weight'), lay.slot('blocks.3.attn.wq.weight')
        bw[s_first] = 0.0
        M = load(self.bake([(self.d / 'l.safetensors', 1.0)], bw=bw))
        self.assertTrue(torch.equal(M['blocks.0.attn.wq.weight'], base['blocks.0.attn.wq.weight']))
        for n in (1, 2, 3):
            self.assertFalse(torch.equal(M[f'blocks.{n}.attn.wq.weight'], base[f'blocks.{n}.attn.wq.weight']))
        M = load(self.bake([(self.d / 'l.safetensors', 1.0)], layer_rules=[('blocks.3.*', 0.0)]))
        self.assertTrue(torch.equal(M['blocks.3.attn.wq.weight'], base['blocks.3.attn.wq.weight']))
        self.assertFalse(torch.equal(M['blocks.0.attn.wq.weight'], base['blocks.0.attn.wq.weight']))
        self.assertNotEqual(s_first, s_last)

    def test_result_is_a_valid_model_and_keeps_every_key(self):
        from diffusers.loaders import single_file_utils as u
        base = make(self.d / 'base.safetensors', 'zimage', 1)
        lora_file(self.d / 'l.safetensors', [('layers.0.feed_forward.w2', base['layers.0.feed_forward.w2.weight'].shape[0],
                                              base['layers.0.feed_forward.w2.weight'].shape[1], 2)], 'kohya')
        M = load(self.bake([(self.d / 'l.safetensors', 1.0)]))
        self.assertEqual(set(M), set(base))
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in M.values()))
        fx.build('zimage').load_state_dict({k: v.float() for k, v in u.convert_z_image_transformer_checkpoint_to_diffusers(dict(M)).items()}, strict=True)

    def test_turbo_models_get_a_warning(self):
        make(self.d / 'krea2_turbo.safetensors', 'krea2', 1)
        w = load(self.d / 'krea2_turbo.safetensors')['blocks.0.attn.wq.weight']
        lora_file(self.d / 'l.safetensors', [('blocks.0.attn.wq', w.shape[0], w.shape[1], 2)], 'kohya')
        logs = []
        self.bake([(self.d / 'l.safetensors', 1.0)], base='krea2_turbo.safetensors', log=logs.append)
        self.assertTrue(any('Turbo' in x for x in logs), logs)
        self.assertTrue(any('moved by' in x for x in logs))


class BakeRefusals(_Dir):
    def test_lora_for_another_model_is_refused_not_ignored(self):
        make(self.d / 'base.safetensors', 'krea2', 1)
        save_file({'lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight': torch.zeros(2, 4),
                   'lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight': torch.zeros(4, 2)}, str(self.d / 'sd.safetensors'))
        with self.assertRaisesRegex(ValueError, 'does not fit.*SD1.5/SDXL'):
            self.bake([(self.d / 'sd.safetensors', 1.0)])
        self.assertFalse((self.d / 'out.safetensors').exists())
        base = make(self.d / 'base.safetensors', 'anima', 1)
        lora_file(self.d / 'k.safetensors', [('blocks.1.attn.wq', 8, 8, 2)], 'kohya')              # a Krea 2 name on an Anima file
        with self.assertRaisesRegex(ValueError, 'does not fit'):
            self.bake([(self.d / 'k.safetensors', 1.0)])

    def test_partial_match_warns(self):
        base = make(self.d / 'base.safetensors', 'krea2', 1)
        w = base['blocks.1.attn.wq.weight']
        lora_file(self.d / 'a.safetensors', [('blocks.1.attn.wq', w.shape[0], w.shape[1], 2), ('blocks.9.attn.wq', 4, 4, 2)], 'kohya')
        logs = []
        self.bake([(self.d / 'a.safetensors', 1.0)], log=logs.append)
        self.assertTrue(any('did not match' in x for x in logs), logs)

    def test_fp8_base_is_refused(self):
        sd = make(self.d / 'base.safetensors', 'krea2', 1)
        sd['blocks.0.attn.wq.weight'] = sd['blocks.0.attn.wq.weight'].to(torch.float8_e4m3fn)
        save_file(sd, str(self.d / 'base.safetensors'))
        lora_file(self.d / 'l.safetensors', [('blocks.1.attn.wq', 8, 8, 2)], 'kohya')
        with self.assertRaisesRegex(ValueError, 'fp8'):
            self.bake([(self.d / 'l.safetensors', 1.0)])

    def test_text_encoder_layers_are_ignored_not_applied(self):
        base = make(self.d / 'base.safetensors', 'krea2', 1)
        w = base['blocks.1.attn.wq.weight']
        lora_file(self.d / 'l.safetensors', [('blocks.1.attn.wq', w.shape[0], w.shape[1], 2)], 'kohya')
        sd = load(self.d / 'l.safetensors')
        sd['lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight'] = torch.zeros(2, 4)
        sd['lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight'] = torch.zeros(4, 2)
        save_file(sd, str(self.d / 'l.safetensors'))
        logs = []
        self.bake([(self.d / 'l.safetensors', 1.0)], log=logs.append)
        self.assertTrue(any('text-encoder' in x for x in logs), logs)


if __name__ == '__main__':
    unittest.main()


class AnalyseDit(_Dir):
    def test_analyse_two_dit_loras_names_slots_and_clash(self):
        for a, mods in {'krea2': ('blocks.1.attn.wq', 'blocks.3.mlp.gate'),
                        'anima': ('blocks.1.self_attn.q_proj', 'blocks.3.mlp.layer1'),
                        'zimage': ('layers.1.attention.out', 'layers.3.feed_forward.w1')}.items():
            pre = 'net.' if a == 'anima' else ''
            base = make(self.d / 'base.safetensors', a, 1, pre)
            ents = [(m, base[pre + m + '.weight'].shape[0], base[pre + m + '.weight'].shape[1], 4) for m in mods]
            lora_file(self.d / 'l1.safetensors', ents, 'kohya')
            lora_file(self.d / 'l2.safetensors', ents, 'peft')
            rep = engine.analyze_loras(self.d / 'base.safetensors',
                                       [self.d / 'l1.safetensors', self.d / 'l2.safetensors'], noop, noop)
            self.assertTrue(rep['model'], a)
            self.assertEqual(engine.names_for(rep)[0], 'IN')
            self.assertEqual(len(rep['loras']), 2)
            for st in rep['loras']:
                self.assertGreater(st['rel_total'], 0)
                names = [b['name'] for b in st['blocks'] if b]
                self.assertTrue(names and all(n.startswith('B') or n in ('IN', 'OUT') for n in names), names)
            self.assertEqual(len(rep['pairs']), 1)
            self.assertEqual(len(rep['pairs'][0]['blocks']), 20)
            duck = engine.suggest_duck(rep, [1.0, 1.0])
            self.assertEqual([len(d) for d in duck], [20, 20])

    def test_names_for_sdxl_and_dit(self):
        self.assertEqual(engine.names_for({'model': None})[1], 'IN00')
        self.assertEqual(len(engine.names_for({'model': 'Krea 2'})), 20)
        self.assertEqual(len(engine.names_for(None)), 20)


class ToolsOnDit(_Dir):
    def test_compare_health_check_and_refusals(self):
        for a in ('krea2', 'anima', 'zimage'):
            pre = 'net.' if a == 'anima' else ''
            make(self.d / 'a.safetensors', a, 1, pre)
            make(self.d / 'b.safetensors', a, 2, pre)
            rep = engine.analyze_difference(self.d / 'a.safetensors', self.d / 'b.safetensors', noop, noop)
            names = [b['name'] for b in rep['blocks'] if b]
            self.assertIn('IN', names, a)
            self.assertTrue(any(n.startswith('B') for n in names), a)
            self.assertEqual(len(engine.suggest_block_weights(rep['blocks'])), 20)
            out = self.d / 'm.safetensors'
            engine.merge_checkpoints(self.d / 'a.safetensors', self.d / 'b.safetensors', None, 0.5, 0, out, False, None,
                                     [1.0] * 20, noop, noop)
            hr = engine.health_report(out, self.d / 'a.safetensors', self.d / 'b.safetensors', noop, noop)
            self.assertTrue(hr['rows'], a)
            self.assertEqual(hr['flagged'], 0, a)
            with self.assertRaisesRegex(ValueError, 'Final blend only supports'):
                engine.blend_checkpoints(self.d / 'a.safetensors', self.d / 'b.safetensors', [1.0] * 20,
                                         self.d / 'x.safetensors', False, noop, noop)
            with self.assertRaisesRegex(ValueError, 'nothing to bake'):
                engine.bake_vae(self.d / 'a.safetensors', self.d / 'b.safetensors', self.d / 'y.safetensors',
                                False, False, noop, noop)

    def test_bake_check_uses_dit_names(self):
        base = make(self.d / 'base.safetensors', 'krea2', 1, '')
        m = 'blocks.1.attn.wq'
        w = base[m + '.weight']
        lora_file(self.d / 'l.safetensors', [(m, w.shape[0], w.shape[1], 4)], 'kohya')
        out = self.bake([(self.d / 'l.safetensors', 1.0)])
        chk = engine.lora_bake_check(self.d / 'base.safetensors', out, noop, noop)
        names = [b['name'] for b in chk['blocks'] if b]
        self.assertTrue(names and all(n.startswith('B') for n in names), names)
