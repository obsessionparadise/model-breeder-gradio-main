"""v2.6: merging Krea 2 / Z-Image / Anima checkpoints with the real engine."""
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

ARCHS = ('krea2', 'zimage', 'anima')


def noop(*a, **k):
    pass


def make(path, arch, seed, prefix='', dtype=torch.bfloat16, layout='original'):
    torch.manual_seed(seed)
    sd = fx.original_state(arch, prefix) if layout == 'original' else fx.diffusers_state(arch)
    sd = {k: (torch.randn_like(v) * 0.5).to(dtype) for k, v in sd.items()}
    save_file(sd, str(path))
    return sd


def load(path):
    with safe_open(str(path), framework='pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}


class _Dir(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def merge(self, a, b, alpha=0.5, mode=0, bw=None, c=None, **kw):
        out = self.d / 'out.safetensors'
        engine.merge_checkpoints(a, b, c, alpha, mode, out, kw.pop('fp16', False), kw.pop('vae', None), bw or [1.0] * 20,
                                 noop, noop, **kw)
        return out


class DitMerge(_Dir):
    def test_weighted_sum_every_model_is_bf16_and_correct(self):
        for a in ARCHS:
            for pfx in ('', 'net.') if a == 'anima' else ('',):
                A = make(self.d / 'a.safetensors', a, 1, pfx)
                B = make(self.d / 'b.safetensors', a, 2, pfx)
                out = self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', 0.25)
                M = load(out)
                self.assertEqual(set(M), set(A), a)
                for k in A:
                    self.assertEqual(M[k].dtype, torch.bfloat16, (a, k))
                    want = (A[k].float() * 0.75 + B[k].float() * 0.25).to(torch.bfloat16)
                    self.assertTrue(torch.allclose(M[k].float(), want.float(), atol=2e-2, rtol=2e-2), (a, k))
                with safe_open(str(out), framework='pt') as f:
                    self.assertEqual(f.metadata()['merge_mode'], 'Weighted Sum')

    def test_block_weights_follow_the_slots(self):
        for a in ARCHS:
            A = make(self.d / 'a.safetensors', a, 1)
            B = make(self.d / 'b.safetensors', a, 2)
            lay = dit.Layout(list(A))
            bw = [0.0] * 20
            bw[19] = 1.0                                   # only the output layer takes Model B
            M = load(self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', 1.0, bw=bw))
            n_out = n_in = 0
            for k in A:
                if A[k].dtype != torch.bfloat16 or A[k].shape != B[k].shape:
                    continue
                same_a = torch.equal(M[k], A[k])
                if lay.slot(k) == 19:
                    n_out += 1
                    self.assertTrue(torch.equal(M[k], B[k]), (a, k))
                else:
                    n_in += 1
                    self.assertTrue(same_a, (a, k))
            self.assertGreater(n_out, 0, a); self.assertGreater(n_in, 5, a)

    def test_all_modes_run_and_stay_finite(self):
        a = 'zimage'
        make(self.d / 'a.safetensors', a, 1); make(self.d / 'b.safetensors', a, 2); make(self.d / 'c.safetensors', a, 3)
        for mode in range(9):
            out = self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', 0.4, mode=mode, c=self.d / 'c.safetensors', beta=0.3)
            M = load(out)
            self.assertTrue(all(torch.isfinite(v.float()).all() for v in M.values()), mode)
            self.assertTrue(all(v.dtype == torch.bfloat16 for v in M.values()), mode)

    def test_result_loads_into_the_real_model(self):
        from diffusers.loaders import single_file_utils as u
        conv = {'krea2': u.convert_krea2_transformer_checkpoint_to_diffusers,
                'zimage': u.convert_z_image_transformer_checkpoint_to_diffusers,
                'anima': u.convert_cosmos_transformer_checkpoint_to_diffusers}
        for a in ARCHS:
            make(self.d / 'a.safetensors', a, 1, 'net.' if a == 'anima' else ''); make(self.d / 'b.safetensors', a, 2, 'net.' if a == 'anima' else '')
            M = load(self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors'))
            model = fx.build(a)
            model.load_state_dict({k: v.float() for k, v in conv[a](dict(M)).items()}, strict=True)

    def test_float32_precision_can_be_forced(self):
        make(self.d / 'a.safetensors', 'krea2', 1); make(self.d / 'b.safetensors', 'krea2', 2)
        M = load(self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', out_dtype='F32'))
        self.assertTrue(all(v.dtype == torch.float32 for v in M.values()))

    def test_diffusers_layout_pairs_merge_too(self):
        make(self.d / 'a.safetensors', 'krea2', 1, layout='diffusers'); make(self.d / 'b.safetensors', 'krea2', 2, layout='diffusers')
        M = load(self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors'))
        self.assertEqual(dit.detect(list(M)).layout, 'diffusers')


class DitRefusals(_Dir):
    def test_refuses_mixed_models(self):
        make(self.d / 'k.safetensors', 'krea2', 1); make(self.d / 'z.safetensors', 'zimage', 1)
        with self.assertRaisesRegex(ValueError, 'Different model types'):
            self.merge(self.d / 'k.safetensors', self.d / 'z.safetensors')
        self.assertFalse((self.d / 'out.safetensors').exists())

    def test_refuses_dit_with_sdxl(self):
        from _helpers import make_ckpt
        make(self.d / 'k.safetensors', 'krea2', 1); make_ckpt(self.d / 'x.safetensors')
        with self.assertRaisesRegex(ValueError, 'not a Krea 2'):
            self.merge(self.d / 'k.safetensors', self.d / 'x.safetensors')
        with self.assertRaisesRegex(ValueError, 'not a Krea 2'):
            self.merge(self.d / 'x.safetensors', self.d / 'k.safetensors')

    def test_refuses_different_naming(self):
        make(self.d / 'a.safetensors', 'zimage', 1); make(self.d / 'b.safetensors', 'zimage', 2, layout='diffusers')
        with self.assertRaisesRegex(ValueError, 'different tensor naming'):
            self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors')

    def test_refuses_fp8_scaled(self):
        make(self.d / 'a.safetensors', 'krea2', 1)
        sd = make(self.d / 'b.safetensors', 'krea2', 2)
        sd['blocks.0.attn.wq.weight'] = sd['blocks.0.attn.wq.weight'].to(torch.float8_e4m3fn)
        sd['blocks.0.attn.wq.scale_weight'] = torch.ones(1)
        save_file(sd, str(self.d / 'b.safetensors'))
        with self.assertRaisesRegex(ValueError, 'fp8|scales'):
            self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors')

    def test_refuses_vae(self):
        make(self.d / 'a.safetensors', 'anima', 1); make(self.d / 'b.safetensors', 'anima', 2)
        with self.assertRaisesRegex(ValueError, 'VAE'):
            self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', vae=self.d / 'a.safetensors')

    def test_model_c_must_match(self):
        make(self.d / 'a.safetensors', 'krea2', 1); make(self.d / 'b.safetensors', 'krea2', 2); make(self.d / 'c.safetensors', 'zimage', 3)
        with self.assertRaisesRegex(ValueError, 'Model C'):
            self.merge(self.d / 'a.safetensors', self.d / 'b.safetensors', mode=1, c=self.d / 'c.safetensors')


if __name__ == '__main__':
    unittest.main()
