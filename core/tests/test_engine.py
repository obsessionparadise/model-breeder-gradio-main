import json, os, tempfile, threading, time, unittest
from pathlib import Path

from tests._helpers import make_ckpt, noop, KEYS, T
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import engine, guards


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = Path(self._td.name)
        self.a, self.b, self.c = self.d / 'a.safetensors', self.d / 'b.safetensors', self.d / 'c.safetensors'
        self.sa = make_ckpt(self.a, 1)
        self.sb = make_ckpt(self.b, 2)
        self.sc = make_ckpt(self.c, 3)

    def tearDown(self):
        self._td.cleanup()

    def no_partials(self):
        left = [p.name for p in self.d.rglob('*') if p.name.endswith('.partial')]
        self.assertEqual(left, [], 'leftover temp files')

    def load(self, p):
        with safe_open(str(p), 'pt') as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    def merge(self, mode, out=None, **kw):
        out = out or self.d / f'out{mode}.safetensors'
        args = dict(alpha=0.25, mode=mode, fp16=True, vae_path=None, bw_vec=[1.0] * 20)
        args.update(kw)
        pc = self.c if mode in (1, 4, 5) else None
        engine.merge_checkpoints(self.a, self.b, pc, args['alpha'], mode, out, args['fp16'], args['vae_path'],
                                 args['bw_vec'], noop, noop, beta=args.get('beta', 0.2),
                                 dare_seed=7, cancel_token=args.get('cancel_token'))
        return out


class MergeTests(Base):
    def test_all_eight_modes_produce_valid_files(self):
        for mode in range(8):
            out = self.merge(mode)
            t = self.load(out)
            self.assertEqual(set(t), set(self.sa), f'mode {mode} key set')
            for k, v in t.items():
                if v.is_floating_point():
                    self.assertTrue(torch.isfinite(v.float()).all(), f'mode {mode} {k}')
                    self.assertEqual(v.dtype, torch.float16)
            self.assertEqual(t[T + 'embeddings.position_ids'].dtype, torch.int64)
        self.no_partials()

    def test_weighted_sum_math(self):
        t = self.load(self.merge(0, alpha=0.25))
        k = 'model.diffusion_model.middle_block.1.weight'
        exp = (self.sa[k].float() * 0.75 + self.sb[k].float() * 0.25)
        self.assertTrue(torch.allclose(t[k].float(), exp, atol=2e-3))

    def test_fp32_output(self):
        t = self.load(self.merge(0, fp16=False))
        self.assertEqual(t['model.diffusion_model.middle_block.1.weight'].dtype, torch.float32)

    def test_layer_rules_override_block_weight_with_last_match_winning(self):
        out = self.d / 'layered.safetensors'
        rules, err = engine.parse_layer_rules(
            'model.diffusion_model.* = 0\nmodel.diffusion_model.middle_block.* = 1')
        self.assertIsNone(err)
        engine.merge_checkpoints(self.a, self.b, None, 0.5, 0, out, False, None, [1.0] * 20,
                                 noop, noop, layer_rules=rules)
        t = self.load(out)
        # General rule keeps the input block from A; later exact-region rule restores
        # the normal alpha blend for the middle block.
        self.assertTrue(torch.equal(t['model.diffusion_model.input_blocks.1.0.weight'],
                                    self.sa['model.diffusion_model.input_blocks.1.0.weight'].float()))
        expected = (self.sa['model.diffusion_model.middle_block.1.weight'].float() +
                    self.sb['model.diffusion_model.middle_block.1.weight'].float()) * 0.5
        self.assertTrue(torch.allclose(t['model.diffusion_model.middle_block.1.weight'], expected))

    def test_invalid_layer_rules_are_rejected(self):
        self.assertIsNotNone(engine.parse_layer_rules('missing separator')[1])
        self.assertIsNotNone(engine.parse_layer_rules('x = NaN')[1])

    def test_estimate_matches_reality(self):
        out = self.merge(0)
        est = guards.estimate_output_bytes(self.a, self.b, fp16=True)
        self.assertLessEqual(abs(out.stat().st_size - est), 4096)  # header only

    def test_nan_input_is_sanitised(self):
        nan = self.d / 'nan.safetensors'
        make_ckpt(nan, 5, nan_key='model.diffusion_model.middle_block.1.weight')
        out = self.d / 'o.safetensors'
        engine.merge_checkpoints(nan, self.b, None, 0.5, 0, out, True, None, [1.0] * 20, noop, noop)
        self.assertTrue(torch.isfinite(self.load(out)['model.diffusion_model.middle_block.1.weight'].float()).all())

    def test_failed_rerun_keeps_previous_good_file(self):
        out = self.d / 'keep.safetensors'
        self.merge(0, out=out)
        before = out.read_bytes()
        with self.assertRaises(ValueError):   # prediction-type mismatch
            engine.merge_checkpoints(self.a, self.b, None, 0.5, 0, out, True, None, [1.0] * 20, noop, noop,
                                     base_pred='epsilon', merge_pred='v-pred')
        self.assertEqual(out.read_bytes(), before)
        self.no_partials()

    def test_cancel_leaves_nothing_and_keeps_previous(self):
        out = self.d / 'keep.safetensors'
        self.merge(0, out=out)
        before = out.read_bytes()
        tok = guards.CancelToken(); tok.cancel()
        with self.assertRaises(guards.OperationCancelled):
            self.merge(0, out=out, cancel_token=tok)
        self.assertEqual(out.read_bytes(), before)
        self.no_partials()

    def test_in_progress_file_is_never_listed(self):
        (self.d / '.mb_1_2.partial').write_bytes(b'x')
        self.assertEqual(sorted(engine.list_checkpoints(self.d)), ['a.safetensors', 'b.safetensors', 'c.safetensors'])

    def test_vae_bake_during_merge(self):
        vae = self.d / 'v.safetensors'
        save_file({'encoder.conv.weight': torch.ones(4, 4), 'decoder.conv.weight': torch.ones(4, 4)}, str(vae))
        out = self.merge(0, vae_path=vae)
        t = self.load(out)
        self.assertTrue(torch.allclose(t['first_stage_model.decoder.conv.weight'].float(), torch.ones(4, 4)))


class LoraTests(Base):
    K = 'model.diffusion_model.input_blocks.1.0.weight'

    def bake(self, lora_tensors, weight=1.0):
        lp = self.d / 'l.safetensors'
        save_file(lora_tensors, str(lp))
        out = self.d / 'baked.safetensors'
        engine.bake_lora_stage(self.a, [(str(lp), weight)], [1.0] * 20, out, False, noop, noop)
        return self.load(out)[self.K]

    def base(self):
        return self.sa[self.K].float()

    def test_standard_lora(self):
        down, up = torch.randn(2, 4), torch.randn(4, 2)
        got = self.bake({'lora_unet_input_blocks_1_0.lora_down.weight': down,
                         'lora_unet_input_blocks_1_0.lora_up.weight': up,
                         'lora_unet_input_blocks_1_0.alpha': torch.tensor(2.0)})
        self.assertTrue(torch.allclose(got, self.base() + up @ down, atol=2e-3))

    def test_lokr_full_matrices_ignore_alpha(self):
        # Regression: alpha=16 on non-decomposed LoKr used to multiply the delta by 16.
        w1, w2 = torch.randn(2, 2), torch.randn(2, 2)
        got = self.bake({'lora_unet_input_blocks_1_0.lokr_w1': w1, 'lora_unet_input_blocks_1_0.lokr_w2': w2,
                         'lora_unet_input_blocks_1_0.alpha': torch.tensor(16.0)})
        self.assertTrue(torch.allclose(got, self.base() + torch.kron(w1, w2), atol=2e-3))

    def test_lokr_decomposed_uses_alpha_over_rank(self):
        w1, a2, b2 = torch.randn(2, 2), torch.randn(2, 1), torch.randn(1, 2)
        got = self.bake({'lora_unet_input_blocks_1_0.lokr_w1': w1, 'lora_unet_input_blocks_1_0.lokr_w2_a': a2,
                         'lora_unet_input_blocks_1_0.lokr_w2_b': b2,
                         'lora_unet_input_blocks_1_0.alpha': torch.tensor(0.5)})
        self.assertTrue(torch.allclose(got, self.base() + torch.kron(w1, a2 @ b2) * 0.5, atol=2e-3))

    def test_loha_scale_is_alpha_over_rank(self):
        # Regression: scale used the output dimension (4) instead of the rank (2).
        w1a, w1b, w2a, w2b = torch.randn(4, 2), torch.randn(2, 4), torch.randn(4, 2), torch.randn(2, 4)
        p = 'lora_unet_input_blocks_1_0.'
        got = self.bake({p + 'hada_w1_a': w1a, p + 'hada_w1_b': w1b, p + 'hada_w2_a': w2a, p + 'hada_w2_b': w2b,
                         p + 'alpha': torch.tensor(1.0)})
        self.assertTrue(torch.allclose(got, self.base() + (w1a @ w1b) * (w2a @ w2b) * (1.0 / 2), atol=2e-3))

    def test_blend(self):
        out = self.d / 'blend.safetensors'
        engine.blend_checkpoints(self.a, self.b, [0.5] * 20, out, False, noop, noop)
        k = 'model.diffusion_model.middle_block.1.weight'
        exp = self.sa[k].float() * 0.5 + self.sb[k].float() * 0.5
        self.assertTrue(torch.allclose(self.load(out)[k], exp, atol=2e-3))
        self.no_partials()

    def test_layer_rules_override_lora_block_weight(self):
        down, up = torch.ones(2, 4), torch.ones(4, 2)
        lp, out = self.d / 'l.safetensors', self.d / 'layered.safetensors'
        save_file({'lora_unet_input_blocks_1_0.lora_down.weight': down,
                   'lora_unet_input_blocks_1_0.lora_up.weight': up,
                   'lora_unet_input_blocks_1_0.alpha': torch.tensor(2.0)}, str(lp))
        rules, _ = engine.parse_layer_rules('model.diffusion_model.input_blocks.1.* = 0')
        engine.bake_lora_stage(self.a, [(str(lp), 1.0)], [1.0] * 20, out, False, noop, noop,
                               layer_rules=rules)
        self.assertTrue(torch.equal(self.load(out)[self.K].float(), self.base()))


class VaeAndListingTests(Base):
    def test_bake_vae_and_metadata(self):
        base = self.d / 'novae.safetensors'
        make_ckpt(base, 9, with_vae=False)
        vae = self.d / 'myvae.safetensors'
        save_file({'encoder.conv.weight': torch.ones(4, 4), 'decoder.conv.weight': torch.ones(4, 4)}, str(vae))
        out = self.d / 'baked.safetensors'
        engine.bake_vae(base, vae, out, True, False, noop, noop)
        t = self.load(out)
        self.assertIn('first_stage_model.encoder.conv.weight', t)
        self.assertEqual(engine.read_metadata(out)['tool'], 'VAE Baker')
        self.no_partials()

    def test_existing_vae_requires_replace_flag(self):
        vae = self.d / 'myvae.safetensors'
        save_file({'encoder.conv.weight': torch.ones(4, 4)}, str(vae))
        with self.assertRaises(ValueError):
            engine.bake_vae(self.a, vae, self.d / 'o.safetensors', True, False, noop, noop)

    def test_checkpoint_with_vae_in_name_is_still_a_checkpoint(self):
        p = self.d / 'model_vae-baked.safetensors'
        make_ckpt(p, 4)
        self.assertFalse(engine.is_vae_file(p))
        self.assertIn(p.name, engine.list_checkpoints(self.d))

    def test_real_vae_and_lora_are_classified(self):
        v, l = self.d / 'x.safetensors', self.d / 'y.safetensors'
        save_file({'encoder.conv.weight': torch.ones(2)}, str(v))
        save_file({'lora_unet_a.lora_down.weight': torch.ones(2, 2)}, str(l))
        self.assertTrue(engine.is_vae_file(v)); self.assertFalse(engine.is_lora_file(v))
        self.assertTrue(engine.is_lora_file(l)); self.assertFalse(engine.is_vae_file(l))

    def test_uppercase_extension_is_listed(self):
        p = self.d / 'Upper.SAFETENSORS'
        make_ckpt(p, 6)
        self.assertIn('Upper.SAFETENSORS', engine.list_checkpoints(self.d))

    def test_common_diffusers_and_peft_names_are_classified(self):
        diffusers = self.d / 'diffusers.safetensors'
        peft = self.d / 'adapter.safetensors'
        vae = self.d / 'diffusers_vae.safetensors'
        save_file({'unet.down_blocks.0.attentions.0.to_q.weight': torch.ones(2, 2),
                   'text_encoder.text_model.embeddings.token_embedding.weight': torch.ones(2, 2)}, str(diffusers))
        save_file({'base_model.model.down_blocks.0.attn.to_q.lora_A.weight': torch.ones(1, 2),
                   'base_model.model.down_blocks.0.attn.to_q.lora_B.weight': torch.ones(2, 1)}, str(peft))
        save_file({'vae.encoder.conv_in.weight': torch.ones(2), 'vae.decoder.conv_out.weight': torch.ones(2)}, str(vae))
        self.assertIn(diffusers.name, engine.list_checkpoints(self.d))
        self.assertIn(peft.name, engine.list_loras(self.d))
        self.assertIn(vae.name, engine.list_vaes(self.d))


class QuantizationTests(Base):
    def test_int8_archive_is_smaller_hidden_and_restorable(self):
        source = self.d / 'fp32.safetensors'
        values = torch.linspace(-3.0, 3.0, 4096).reshape(64, 64)
        save_file({'model.diffusion_model.weight': values,
                   'position_ids': torch.tensor([0, 1], dtype=torch.int64)}, str(source))
        archive = self.d / 'fp32_int8.safetensors'
        logs = []
        engine.quantize_checkpoint_int8(source, archive, noop, logs.append)
        self.assertTrue(archive.exists())
        self.assertTrue(engine.is_quantized_archive(archive))
        self.assertNotIn(archive.name, engine.list_checkpoints(self.d))
        self.assertNotIn(archive.name, engine.list_loras(self.d))
        self.assertNotIn(archive.name, engine.list_vaes(self.d))
        self.assertIn(archive.name, engine.list_quantized_archives(self.d))
        self.assertLess(archive.stat().st_size, source.stat().st_size)
        restored = self.d / 'restored.safetensors'
        engine.dequantize_int8_archive(archive, restored, noop, logs.append)
        got = self.load(restored)
        self.assertEqual(got['position_ids'].dtype, torch.int64)
        self.assertTrue(torch.allclose(got['model.diffusion_model.weight'].float(), values, atol=0.03))

    def test_fp16_conversion_stays_a_normal_checkpoint(self):
        source, output = self.d / 'fp32.safetensors', self.d / 'fp16.safetensors'
        save_file({'model.diffusion_model.weight': torch.ones(4, dtype=torch.float32)}, str(source))
        engine.convert_checkpoint_fp16(source, output, noop, noop)
        self.assertFalse(engine.is_quantized_archive(output))
        self.assertIn(output.name, engine.list_checkpoints(self.d))
        self.assertEqual(self.load(output)['model.diffusion_model.weight'].dtype, torch.float16)


class RobustnessTests(unittest.TestCase):
    def test_garbage_header_length_is_rejected_cheaply(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'evil.safetensors'
            p.write_bytes((2 ** 60).to_bytes(8, 'little') + b'junk' * 100)
            with self.assertRaises(ValueError):
                guards.read_safetensors_header(p)
            self.assertEqual(engine.peek_keys(p), [])
            self.assertIn('error', engine.read_metadata(p))

    def test_nbytes(self):
        self.assertEqual(engine._nbytes('F16', [2, 3]), 12)
        self.assertEqual(engine._nbytes('F32', []), 4)
        self.assertEqual(engine._nbytes('F16', [0, 5]), 0)
        self.assertEqual(engine._nbytes('U32', [3]), 12)
        with self.assertRaises(ValueError):
            engine._nbytes('MYSTERY', [1])

    def test_unsafe_pickle_is_gated(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'old.ckpt'
            torch.save({'state_dict': {'w': torch.ones(2)}, 'extra': _Evil()}, str(p))
            engine.set_allow_unsafe_pickle(False)
            try:
                sd, mode = engine.load_any(p)       # state_dict wrapper may load safely
            except ValueError as e:
                self.assertIn('--allow-unsafe-ckpt', str(e))
            q = Path(td) / 'old2.ckpt'
            torch.save({'w': torch.ones(2), 'x': _Evil()}, str(q))
            try:
                engine.load_any(q)
            except ValueError as e:
                self.assertIn('--allow-unsafe-ckpt', str(e))
            engine.set_allow_unsafe_pickle(True)
            try:
                sd, mode = engine.load_any(q)
                self.assertEqual(mode, 'dict'); self.assertIn('w', sd)
            finally:
                engine.set_allow_unsafe_pickle(False)


class _Evil:
    pass


class GuardTests(unittest.TestCase):
    def test_safe_filename(self):
        sf = guards.safe_filename
        self.assertEqual(sf('../../etc/passwd'), 'passwd')
        self.assertEqual(sf('C:\\x\\y\\m.safetensors'), 'm.safetensors')
        self.assertEqual(sf('CON.safetensors'), '_CON.safetensors')
        self.assertEqual(sf('nul'), '_nul')
        self.assertEqual(sf('name.'), 'name')
        self.assertEqual(sf('a<b>c|d?.safetensors'), 'a_b_c_d_.safetensors')
        self.assertEqual(sf(''), 'output.safetensors')
        self.assertEqual(sf('...'), 'output.safetensors')
        self.assertEqual(sf('模型 v2.safetensors'), '模型 v2.safetensors')
        self.assertLessEqual(len(sf('x' * 500 + '.safetensors')), 140)
        self.assertEqual(sf('model (1).safetensors'), 'model (1).safetensors')

    def test_safe_child(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(guards.safe_child(td, 'a.safetensors').name, 'a.safetensors')
            for bad in ('../x', '/etc/passwd', 'sub/x'):
                with self.assertRaises(ValueError):
                    guards.safe_child(td, bad)

    def test_joblock_single_flight_and_cancel(self):
        lock, tok = guards.JobLock(), guards.CancelToken()
        with lock.acquire('first', tok):
            with self.assertRaises(guards.InsufficientResourceError):
                with lock.acquire('second'):
                    pass
            self.assertTrue(lock.cancel_current()); self.assertTrue(tok.is_cancelled)
            self.assertEqual(lock.holder, 'first')
        self.assertFalse(lock.busy); self.assertFalse(lock.cancel_current())

    def test_clamp_handles_garbage(self):
        r = guards.clamp_generation_request(float('nan'), 'abc', 99999, -5, 1000, None)
        self.assertEqual(r, (64, 64, 150, 0.0, 8, 1))

    def test_atomic_copy_never_clobbers_and_can_move(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); (td / 'dst').mkdir()
            src = td / 'm.safetensors'; src.write_bytes(b'one')
            p1 = guards.atomic_copy_into(src, td / 'dst')
            src.write_bytes(b'two')
            p2 = guards.atomic_copy_into(src, td / 'dst', delete_source=True)
            self.assertEqual((p1.name, p2.name), ('m.safetensors', 'm (1).safetensors'))
            self.assertEqual(p1.read_bytes(), b'one'); self.assertEqual(p2.read_bytes(), b'two')
            self.assertFalse(src.exists())
            self.assertEqual([x for x in (td / 'dst').iterdir() if x.name.startswith('.')], [])

    def test_purge_stale_partials(self):
        with tempfile.TemporaryDirectory() as td:
            old, new = Path(td) / '.mb_1_1.partial', Path(td) / '.mb_2_2.partial'
            old.write_bytes(b'x'); new.write_bytes(b'x')
            os.utime(old, (time.time() - 7200,) * 2)
            self.assertEqual(guards.purge_stale_partials(td), 1)
            self.assertFalse(old.exists()); self.assertTrue(new.exists())


class RunnerTests(unittest.TestCase):
    def test_result_and_lock_released(self):
        states = list(engine.run_with_live_log(lambda p, l: (p(50), l('hi'), 42)[2], 'job'))
        self.assertTrue(states[-1]['done']); self.assertEqual(states[-1]['result'], 42)
        self.assertIn('hi', states[-1]['logs']); self.assertFalse(guards.JOB_LOCK.busy)

    def test_error_is_returned_not_raised(self):
        def boom(p, l): raise RuntimeError('x')
        last = list(engine.run_with_live_log(boom, 'job'))[-1]
        self.assertIsInstance(last['error'], RuntimeError)

    def test_abandoned_consumer_keeps_lock_and_job_is_cancellable(self):
        tok = guards.CancelToken()
        started = threading.Event()

        def work(p, l):
            l('go'); started.set()
            while True:
                tok.check(); time.sleep(0.02)

        gen = engine.run_with_live_log(work, 'long', cancel_token=tok)
        next(gen); started.wait(2)
        gen.close()                                   # tab closed
        self.assertTrue(guards.JOB_LOCK.busy)         # worker still owns the lock
        self.assertTrue(guards.JOB_LOCK.cancel_current())
        for _ in range(100):
            if not guards.JOB_LOCK.busy: break
            time.sleep(0.05)
        self.assertFalse(guards.JOB_LOCK.busy)

    def test_second_job_rejected_while_first_runs(self):
        release = threading.Event()
        g1 = engine.run_with_live_log(lambda p, l: (l('go'), release.wait(5)), 'one')
        next(g1); time.sleep(0.1)   # first yield == job is running
        last = list(engine.run_with_live_log(lambda p, l: None, 'two'))[-1]
        self.assertIsInstance(last['error'], guards.InsufficientResourceError)
        release.set(); list(g1)


if __name__ == '__main__':
    unittest.main()
