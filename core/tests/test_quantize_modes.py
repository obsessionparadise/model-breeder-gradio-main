"""Multi-format quantizer: FP8 (plain/scaled), NVFP4, INT4, BF16 + restore."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402

noop = lambda *a, **k: None  # noqa: E731


def _sd():
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05  # noqa: E731
    return {'model.diffusion_model.a.weight': r(256, 512),
            'model.diffusion_model.conv.weight': r(64, 32, 3, 3),
            'model.diffusion_model.norm.weight': r(8192),
            'model.diffusion_model.b.bias': r(256),
            'model.diffusion_model.odd.weight': r(100, 50),
            'first_stage_model.decoder.w.weight': r(64, 128),
            'ids': torch.arange(10)}


class QuantModes(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.sd = _sd()
        self.src = self.d / 'src.safetensors'
        save_file(self.sd, str(self.src))

    def tearDown(self):
        self._t.cleanup()

    def run_mode(self, mode, **kw):
        out = self.d / f'{mode}.safetensors'
        logs = []
        st = engine.quantize_checkpoint(self.src, out, mode, noop, logs.append, **kw)
        return out, st, logs

    def test_plain_fp8_dtypes_and_protection(self):
        for mode, dt in (('fp8_e4m3', 'F8_E4M3'), ('fp8_e5m2', 'F8_E5M2')):
            out, st, _ = self.run_mode(mode)
            h = engine.sf_header(out)
            self.assertEqual(h['model.diffusion_model.a.weight']['dtype'], dt)
            self.assertEqual(h['model.diffusion_model.conv.weight']['dtype'], dt)
            for k in ('model.diffusion_model.norm.weight', 'model.diffusion_model.b.bias',
                      'first_stage_model.decoder.w.weight'):
                self.assertEqual(h[k]['dtype'], 'F16', k)
            self.assertEqual(h['ids']['dtype'], 'I64')
            self.assertFalse(engine.is_quantized_archive(out))
            self.assertLess(st['rel_rmse'], 0.08)
            self.assertLess(out.stat().st_size, self.src.stat().st_size)

    def test_keep_sensitive_off_quantizes_vae_too(self):
        out, _st, _ = self.run_mode('fp8_e4m3', keep_sensitive=False)
        h = engine.sf_header(out)
        self.assertEqual(h['first_stage_model.decoder.w.weight']['dtype'], 'F8_E4M3')
        # 1-D tensors (norm scales, biases) are never quantized, whatever the switch says
        self.assertEqual(h['model.diffusion_model.norm.weight']['dtype'], 'F16')

    def test_bf16(self):
        out, _st, _ = self.run_mode('bf16')
        with safe_open(str(out), 'pt') as f:
            self.assertEqual(f.get_tensor('model.diffusion_model.a.weight').dtype, torch.bfloat16)
            self.assertEqual(f.get_tensor('ids').dtype, torch.int64)

    def test_archives_roundtrip(self):
        limits = {'fp8_scaled': 0.04, 'nvfp4': 0.14, 'int4': 0.14}
        for mode, lim in limits.items():
            out, st, _ = self.run_mode(mode)
            self.assertTrue(engine.is_quantized_archive(out), mode)
            self.assertIn(out.name, engine.list_quantized_archives(self.d))
            self.assertLess(out.stat().st_size, self.src.stat().st_size)
            back = self.d / f'{mode}_back.safetensors'
            engine.restore_quantized(out, back, noop, noop)
            self.assertFalse(engine.is_quantized_archive(back))
            self.assertEqual(set(engine.sf_header(back)) - {'__metadata__'}, set(self.sd), mode)
            with safe_open(str(back), 'pt') as f:
                for k, ref in self.sd.items():
                    t = f.get_tensor(k)
                    self.assertEqual(list(t.shape), list(ref.shape), (mode, k))
                    if ref.dtype.is_floating_point:
                        err = ((t.float() - ref).norm() / ref.norm()).item()
                        self.assertLess(err, lim, (mode, k))
                self.assertTrue(torch.equal(f.get_tensor('ids'), self.sd['ids']))
            self.assertLess(st['rel_rmse'], lim)

    def test_fp8_scaled_uses_comfy_layout(self):
        out, _st, _ = self.run_mode('fp8_scaled')
        h = engine.sf_header(out)
        base = 'model.diffusion_model.a'
        self.assertEqual(h[base + '.weight']['dtype'], 'F8_E4M3')
        self.assertEqual(h[base + '.weight_scale']['dtype'], 'F32')
        self.assertEqual(h[base + '.comfy_quant']['dtype'], 'U8')
        self.assertNotIn('model.diffusion_model.b.weight_scale', h)

    def test_nvfp4_packing_and_ineligible_tensor(self):
        out, _st, _ = self.run_mode('nvfp4')
        h = engine.sf_header(out)
        a = h['model.diffusion_model.a.weight']
        self.assertEqual((a['dtype'], a['shape']), ('U8', [256, 256]))
        self.assertEqual(h['__mbq_scale__.model.diffusion_model.a.weight']['shape'], [256, 32])
        # 50 columns are not a multiple of 16, so that tensor must stay 16-bit
        self.assertEqual(h['model.diffusion_model.odd.weight']['dtype'], 'F16')
        # conv [64,32,3,3] flattens to 288 columns -> eligible, shape restored from the sidecar
        self.assertEqual(h['model.diffusion_model.conv.weight']['shape'], [64, 144])

    def test_nibble_math(self):
        x = torch.tensor([[0.0, 0.5, -1.0, 1.4, 2.4, -3.1, 4.9, 6.0] * 2])
        q, sc, gs = engine._q_nvfp4(x)
        rec = engine._dq_nvfp4(q, sc, gs)
        self.assertEqual(rec.shape, x.shape)
        self.assertLess((rec - x).abs().max().item(), 1.0)   # widest E2M1 gap is 4 -> 6
        packed = torch.tensor([[0x21, 0xF0]], dtype=torch.uint8)
        self.assertEqual(engine._unpack_nibbles(packed).tolist(), [[1, 2, 0, 15]])

    def test_rejects_archive_input_and_unknown_mode(self):
        out, _st, _ = self.run_mode('int4')
        with self.assertRaises(ValueError):
            engine.quantize_checkpoint(out, self.d / 'x.safetensors', 'fp8_e4m3', noop, noop)
        with self.assertRaises(ValueError):
            engine.quantize_checkpoint(self.src, self.d / 'y.safetensors', 'nope', noop, noop)

    def test_cancel_leaves_no_partial_file(self):
        import guards
        tok = guards.CancelToken()
        tok.cancel()
        with self.assertRaises(Exception):
            engine.quantize_checkpoint(self.src, self.d / 'c.safetensors', 'int4', noop, noop, cancel_token=tok)
        self.assertEqual([p.name for p in self.d.glob('c.*')], [])

    def test_legacy_int8_still_works(self):
        arc = self.d / 'i8.safetensors'
        engine.quantize_checkpoint_int8(self.src, arc, noop, noop)
        self.assertTrue(engine.is_quantized_archive(arc))
        back = self.d / 'i8b.safetensors'
        engine.restore_quantized(arc, back, noop, noop)
        self.assertEqual(set(engine.sf_header(back)) - {'__metadata__'}, set(self.sd))


class QuantUi(unittest.TestCase):
    def test_actions_cover_every_mode_and_help_renders(self):
        import app
        for mode, (label, _k, _d) in engine.QUANT_MODES.items():
            self.assertIn(label, app.QUANT_ACTIONS)
            self.assertEqual(app.QUANT_MODE_ACTIONS[label], mode)
            self.assertIn('mb-muted', app.quant_help_html(label))
        self.assertIn(app.QUANT_RESTORE, app.QUANT_ACTIONS)
        self.assertEqual(len(app.QUANT_ACTIONS), len(set(app.QUANT_ACTIONS)))


if __name__ == '__main__':
    unittest.main()
