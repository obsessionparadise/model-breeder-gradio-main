"""v2.6: Krea 2 / Z-Image / Anima support layer (dit.py), checked against the real diffusers models and converters."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _dit_fixtures as fx
import dit

ARCHS = ('krea2', 'zimage', 'anima')


def converter(arch):
    from diffusers.loaders import single_file_utils as u
    return {'krea2': u.convert_krea2_transformer_checkpoint_to_diffusers, 'zimage': u.convert_z_image_transformer_checkpoint_to_diffusers,
            'anima': u.convert_cosmos_transformer_checkpoint_to_diffusers}[arch]


class FixtureTruth(unittest.TestCase):
    """The fixtures themselves must be real: the official converter turns them into exactly the model's keys."""

    def test_original_layout_is_what_diffusers_converts(self):
        for a in ARCHS:
            for pfx in (('', 'net.') if a == 'anima' else ('', 'model.diffusion_model.')):
                m = fx.build(a)
                c = converter(a)(dict(fx.original_state(a, pfx)))
                self.assertEqual(set(c), set(m.state_dict()), (a, pfx))
                m.load_state_dict(c, strict=True)


class Detection(unittest.TestCase):
    def test_detects_every_layout_and_prefix(self):
        for a in ARCHS:
            d = dit.detect(list(fx.diffusers_state(a)))
            self.assertEqual((d.arch, d.layout), (a, 'diffusers'))
            for pfx in ('', 'diffusion_model.', 'model.diffusion_model.', 'net.'):
                d = dit.detect(list(fx.original_state(a, pfx)))
                self.assertEqual((d.arch, d.layout, d.prefix), (a, 'original', pfx), (a, pfx))

    def test_other_models_are_not_detected(self):
        self.assertIsNone(dit.detect(['model.diffusion_model.input_blocks.1.0.weight', 'cond_stage_model.transformer.x']))
        self.assertIsNone(dit.detect(['conditioner.embedders.0.x', 'model.diffusion_model.middle_block.1.w']))
        self.assertIsNone(dit.detect(['layers.0.attention.qkv.weight', 'noise_refiner.0.x']))        # Lumina2-like, no Z-Image pads
        self.assertIsNone(dit.detect([]))

    def test_fp8_scaled_files_are_refused(self):
        self.assertIsNone(dit.scaled_fp8_problem({'a': {'dtype': 'BF16'}, '__metadata__': {}}))
        self.assertIn('fp8', dit.scaled_fp8_problem({'a.weight': {'dtype': 'F8_E4M3'}}))
        self.assertIn('scales', dit.scaled_fp8_problem({'a.scale_weight': {'dtype': 'F32'}}))
        self.assertIn('scales', dit.scaled_fp8_problem({'a.comfy_quant': {'dtype': 'U8'}}))


class Slots(unittest.TestCase):
    def test_every_tensor_gets_a_slot_in_range_and_blocks_run_in_order(self):
        for a in ARCHS:
            for sd in (fx.original_state(a), fx.diffusers_state(a)):
                lay = dit.Layout(list(sd))
                slots = {k: lay.slot(k) for k in sd}
                self.assertTrue(all(0 <= s <= 19 for s in slots.values()), a)
                self.assertTrue(any(s == 19 for s in slots.values()), f'{a}: no output slot')
                main = sorted((int(k.split('.')[1]), s) for k, s in slots.items() if k.split('.')[0] in ('blocks', 'transformer_blocks', 'layers'))
                self.assertEqual([s for _, s in main], sorted(s for _, s in main), a)         # never goes backwards
                self.assertEqual(lay.n_main, 4)
                self.assertTrue(set(lay.category(k) for k in sd) <= {'input', 'mid', 'output'})

    def test_groups_cover_the_main_stack_evenly(self):
        keys = [f'blocks.{i}.attn.wq.weight' for i in range(28)] + ['txtfusion.projector.weight', 'last.linear.weight']
        lay = dit.Layout(keys)
        slots = [lay.slot(f'blocks.{i}.attn.wq.weight') for i in range(28)]
        self.assertEqual(slots[0], 1); self.assertEqual(slots[-1], 18)
        self.assertEqual(len(set(slots)), 18)
        self.assertEqual(lay.slot('txtfusion.projector.weight'), 0); self.assertEqual(lay.slot('last.linear.weight'), 19)

    def test_prefix_does_not_change_the_slot(self):
        sd = fx.original_state('anima'); sp = fx.original_state('anima', 'net.')
        a, b = dit.Layout(list(sd)), dit.Layout(list(sp))
        for k in sd:
            self.assertEqual(a.slot(k), b.slot('net.' + k))


class Names(unittest.TestCase):
    def test_to_diffusers_name_matches_the_official_converter(self):
        for a in ('krea2', 'anima'):
            sd = fx.original_state(a)
            official = set(converter(a)(dict(sd)))
            mine = {dit.to_diffusers_name(a, k) for k in sd}
            # norms/scale tables are renamed by the converter but are never LoRA targets; compare the module (weight) names
            for k in sd:
                if k.endswith('.weight') and sd[k].ndim == 2:
                    self.assertIn(dit.to_diffusers_name(a, k), official, (a, k))
        sd = fx.original_state('zimage')
        official = set(converter('zimage')(dict(sd)))
        for k in sd:
            if k.endswith('.weight') and sd[k].ndim == 2 and '.qkv.' not in k and not k.startswith(('x_embedder', 'final_layer')):
                self.assertIn(dit.to_diffusers_name('zimage', k), official, k)

    def test_naming_is_stable_when_applied_to_the_other_layout(self):
        for a in ARCHS:
            for k in fx.diffusers_state(a):
                self.assertEqual(dit.to_diffusers_name(a, k), k, (a, k))


def shapes(sd):
    return {k: tuple(v.shape) for k, v in sd.items()}


class LoraTargets(unittest.TestCase):
    def resolver(self, arch, layout='original', prefix=''):
        sd = fx.original_state(arch, prefix) if layout == 'original' else fx.diffusers_state(arch)
        return dit.LoraResolver(list(sd), shapes(sd)), sd

    def test_krea2_every_style_hits_the_same_tensor(self):
        r, sd = self.resolver('krea2')
        want = 'blocks.2.attn.wq.weight'
        for name in ('diffusion_model.blocks.2.attn.wq', 'base_model.model.blocks.2.attn.wq', 'transformer.transformer_blocks.2.attn.to_q',
                     'lora_unet_blocks_2_attn_wq', 'blocks.2.attn.wq', 'lora_transformer_transformer_blocks_2_attn_to_q'):
            p = r.resolve(name)
            self.assertIsNotNone(p, name)
            self.assertEqual([t.key for t in p.targets], [want], name)
        # ai-toolkit style standalone names
        for name, key in (('diffusion_model.first', 'first.weight'), ('diffusion_model.last.linear', 'last.linear.weight'),
                          ('diffusion_model.tmlp.0', 'tmlp.0.weight'), ('diffusion_model.txtmlp.3', 'txtmlp.3.weight'),
                          ('diffusion_model.txtfusion.layerwise_blocks.0.attn.wo', 'txtfusion.layerwise_blocks.0.attn.wo.weight'),
                          ('diffusion_model.blocks.1.mlp.gate', 'blocks.1.mlp.gate.weight')):
            self.assertEqual([t.key for t in r.resolve(name).targets], [key], name)
        self.assertIsNone(r.resolve('diffusion_model.blocks.99.attn.wq'))
        self.assertIsNone(r.resolve('lora_unet_something_else'))

    def test_anima_styles(self):
        r, sd = self.resolver('anima', prefix='net.')
        for name in ('diffusion_model.blocks.1.self_attn.q_proj', 'transformer.transformer_blocks.1.attn1.to_q',
                     'lora_unet_blocks_1_self_attn_q_proj'):
            self.assertEqual([t.key for t in r.resolve(name).targets], ['net.blocks.1.self_attn.q_proj.weight'], name)
        self.assertEqual([t.key for t in r.resolve('diffusion_model.blocks.0.cross_attn.output_proj').targets],
                         ['net.blocks.0.cross_attn.output_proj.weight'])
        self.assertEqual([t.key for t in r.resolve('diffusion_model.blocks.0.mlp.layer1').targets], ['net.blocks.0.mlp.layer1.weight'])

    def test_zimage_split_lora_onto_fused_checkpoint_uses_the_right_rows(self):
        r, sd = self.resolver('zimage')
        qkv = sd['layers.1.attention.qkv.weight']
        d = qkv.shape[0] // 3
        for i, p in enumerate('qkv'):
            for name in (f'diffusion_model.layers.1.attention.to_{p}', f'lora_unet_layers_1_attention_to_{p}', f'transformer.layers.1.attention.to.{p}'):
                plan = r.resolve(name)
                self.assertEqual(plan.delta_shape, (d, qkv.shape[1]), name)
                t = plan.targets[0]
                self.assertEqual((t.key, t.src, t.dst), ('layers.1.attention.qkv.weight', None, slice(i * d, (i + 1) * d)), name)
        full = r.resolve('lora_unet_layers_1_attention_qkv')
        self.assertEqual(full.delta_shape, tuple(qkv.shape))
        self.assertEqual(r.resolve('diffusion_model.layers.0.attention.to_out.0').targets[0].key, 'layers.0.attention.out.weight')
        self.assertEqual(r.resolve('lora_unet_layers_0_attention_out').targets[0].key, 'layers.0.attention.out.weight')
        self.assertEqual(r.resolve('diffusion_model.layers.2.feed_forward.w1').targets[0].key, 'layers.2.feed_forward.w1.weight')
        self.assertEqual(r.resolve('lora_unet_noise_refiner_0_attention_to_k').targets[0].dst, slice(32, 64))

    def test_zimage_fused_lora_onto_split_checkpoint(self):
        r, sd = self.resolver('zimage', 'diffusers')
        plan = r.resolve('lora_unet_layers_1_attention_qkv')
        self.assertEqual(plan.delta_shape[0], 96)
        self.assertEqual([(t.key, t.src, t.dst) for t in plan.targets],
                         [(f'layers.1.attention.to_{p}.weight', slice(i * 32, (i + 1) * 32), None) for i, p in enumerate('qkv')])
        self.assertEqual(r.resolve('diffusion_model.layers.1.attention.to_k').targets[0].key, 'layers.1.attention.to_k.weight')

    def test_vector_and_norm_tensors_are_never_targets(self):
        r, sd = self.resolver('krea2')
        self.assertIsNone(r.resolve('diffusion_model.blocks.0.attn.qknorm.qnorm'))
        self.assertIsNone(r.resolve('diffusion_model.blocks.0.prenorm'))


if __name__ == '__main__':
    unittest.main()
