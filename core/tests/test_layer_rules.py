"""Regression tests for the layer-rule audit: every test here fails on the code as it was shipped
(or, where noted, guards behaviour that the fix must keep)."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._helpers import make_ckpt, noop
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import engine
import guards

ROOT = Path(__file__).resolve().parent.parent
MID = 'model.diffusion_model.middle_block.1.weight'
INP = 'model.diffusion_model.input_blocks.1.0.weight'


def _load(p):
    with safe_open(str(p), 'pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}


class _Workdir(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = Path(self._td.name)
        self.a, self.b, self.c = (self.d / f'{n}.safetensors' for n in 'abc')
        self.sa, self.sb, self.sc = make_ckpt(self.a, 1), make_ckpt(self.b, 2), make_ckpt(self.c, 3)

    def tearDown(self):
        self._td.cleanup()

    def merge(self, mode, rules=None, out=None, logs=None, **kw):
        out = out or self.d / f'm{mode}_{len(list(self.d.iterdir()))}.safetensors'
        alpha, beta = kw.pop('alpha', 0.5), kw.pop('beta', 0.2)
        ratio = [alpha] * 20 if mode >= 4 else None
        bratio = [beta] * 20 if mode >= 4 else None
        engine.merge_checkpoints(self.a, self.b, self.c if mode in (1, 4, 5) else None, alpha, mode, out, False,
                                 None, [1.0] * 20, noop, (logs.append if logs is not None else noop), beta=beta,
                                 alpha_ratio_vec=ratio, beta_ratio_vec=bratio, dare_seed=3, layer_rules=rules, **kw)
        return out


class LayerRuleSemantics(_Workdir):
    def test_zero_multiplier_keeps_model_a_for_every_method(self):
        # Sum Twice / Triple Sum used to keep blending Model C in through β even at "0".
        rules, _ = engine.parse_layer_rules('model.diffusion_model.middle_block.* = 0')
        for mode in range(8):
            got = _load(self.merge(mode, rules))[MID]
            self.assertTrue(torch.allclose(got, self.sa[MID].float(), atol=1e-3), f'mode {mode}')

    def test_one_multiplier_is_the_normal_merge_for_every_method(self):
        rules, _ = engine.parse_layer_rules('model.diffusion_model.* = 1')
        for mode in range(8):
            plain, ruled = _load(self.merge(mode)), _load(self.merge(mode, rules))
            for k in plain:
                self.assertTrue(torch.equal(plain[k], ruled[k]), f'mode {mode} {k}')

    def test_dare_drop_rate_is_never_scaled_by_a_rule(self):
        rules, _ = engine.parse_layer_rules('model.diffusion_model.middle_block.* = 0.5')
        out = _load(self.merge(6, rules, beta=0.6))[MID]
        da, db = self.sa[MID].float(), self.sb[MID].float()
        mask = engine.dare_mask(da.shape, 1 - 0.6, engine.key_seed(MID, 3))
        expect = da + 0.5 * 0.5 * (db - da) * mask.float() / 0.4
        self.assertTrue(torch.allclose(out, expect, atol=2e-3))


class RuleParsingAndDiagnostics(_Workdir):
    def test_comments_and_limits(self):
        rules, err = engine.parse_layer_rules('# header\nmodel.* = 0.5   # trailing note\n\n  # indented\n')
        self.assertIsNone(err)
        self.assertEqual(rules, [('model.*', 0.5)])
        self.assertIsNotNone(engine.parse_layer_rules('x' * 400 + ' = 1')[1])
        self.assertIsNotNone(engine.parse_layer_rules('\n'.join(f'a{i}.* = 1' for i in range(501)))[1])
        self.assertIsNone(engine.parse_layer_rules('\n'.join(f'a{i}.* = 1' for i in range(500)))[1])

    def test_rule_matching_nothing_is_reported_in_a_merge(self):
        rules, _ = engine.parse_layer_rules('middle_block.* = 0.3\nmodel.diffusion_model.input_blocks.* = 0.3')
        logs = []
        self.merge(0, rules, logs=logs)
        text = '\n'.join(logs)
        self.assertIn('⚠ Layer rule "middle_block.* = 0.3" matches no tensor', text)
        self.assertRegex(text, r'model\.diffusion_model\.input_blocks\.\* = 0\.3\s+->\s+2 tensor')

    def test_rule_matching_nothing_is_reported_in_a_bake(self):
        lp = self.d / 'l.safetensors'
        save_file({'lora_unet_input_blocks_1_0.lora_down.weight': torch.ones(2, 4),
                   'lora_unet_input_blocks_1_0.lora_up.weight': torch.ones(4, 2)}, str(lp))
        # the LoRA only touches input_blocks.1 — a rule for the middle block cannot change anything
        rules, _ = engine.parse_layer_rules('model.diffusion_model.middle_block.* = 0\n'
                                            'model.diffusion_model.input_blocks.1.* = 0.5')
        logs = []
        engine.bake_lora_stage(self.a, [(str(lp), 1.0)], [1.0] * 20, self.d / 'o.safetensors', False, noop,
                               logs.append, layer_rules=rules)
        text = '\n'.join(logs)
        self.assertIn('matches no tensor in the layers these LoRAs change', text)
        self.assertRegex(text, r'input_blocks\.1\.\* = 0\.5\s+->\s+1 tensor')


class NonFiniteInputs(_Workdir):
    def test_parsers_reject_nan_and_inf(self):
        for bad in ('nan', 'inf', '-inf'):
            self.assertIsNotNone(engine.parse_bw(','.join([bad] + ['1'] * 19))[1], bad)
            self.assertIsNotNone(engine.parse_ratio(bad)[1], bad)
            self.assertIsNotNone(engine.parse_ratio(','.join([bad] + ['1'] * 19))[1], bad)
        self.assertIsNone(engine.parse_bw(','.join(['1'] * 20))[1])

    def test_require_finite(self):
        guards.require_finite([0, 1.5, -2], 'x')
        guards.require_finite(None, 'x')
        guards.require_finite(0.5, 'x')
        for bad in ([float('nan')], [float('inf')], ['abc'], float('-inf')):
            with self.assertRaises(ValueError):
                guards.require_finite(bad, 'x')

    def test_bake_with_nan_weight_is_refused_instead_of_zeroing_the_layer(self):
        lp, out = self.d / 'l.safetensors', self.d / 'o.safetensors'
        save_file({'lora_unet_input_blocks_1_0.lora_down.weight': torch.ones(2, 4),
                   'lora_unet_input_blocks_1_0.lora_up.weight': torch.ones(4, 2)}, str(lp))
        bw = [1.0] * 20
        bw[2] = float('nan')
        with self.assertRaises(ValueError):
            engine.bake_lora_stage(self.a, [(str(lp), 1.0)], bw, out, False, noop, noop)
        with self.assertRaises(ValueError):
            engine.bake_lora_stage(self.a, [(str(lp), float('nan'))], [1.0] * 20, out, False, noop, noop)
        with self.assertRaises(ValueError):
            engine.bake_lora_stage(self.a, [(str(lp), 1.0)], [1.0] * 20, out, False, noop, noop, unet_w=float('inf'))
        self.assertFalse(out.exists())
        self.assertEqual([p.name for p in self.d.iterdir() if p.name.endswith('.partial')], [])

    def test_merge_with_nan_inputs_is_refused_before_anything_is_written(self):
        out = self.d / 'o.safetensors'
        for kw in ({'alpha': float('nan')}, {'beta': float('inf')}):
            with self.assertRaises(ValueError):
                self.merge(0, out=out, **kw)
        with self.assertRaises(ValueError):
            engine.merge_checkpoints(self.a, self.b, None, 0.5, 4, out, False, None, [1.0] * 20, noop, noop,
                                     alpha_ratio_vec=[float('nan')] * 20, beta_ratio_vec=[0.2] * 20)
        self.assertFalse(out.exists())


class Fp16ConversionOverflow(_Workdir):
    def test_conversion_never_creates_infinities(self):
        src, out = self.d / 'big.safetensors', self.d / 'big16.safetensors'
        save_file({'model.diffusion_model.w': torch.tensor([[1.0e6, -1.0e6], [3.0, 0.5]], dtype=torch.bfloat16)},
                  str(src))
        engine.convert_checkpoint_fp16(src, out, noop, noop)
        got = _load(out)['model.diffusion_model.w']
        self.assertEqual(got.dtype, torch.float16)
        self.assertTrue(torch.isfinite(got.float()).all())
        self.assertEqual(float(got[0, 0]), 65504.0)

    def test_int8_roundtrip_is_finite(self):
        src, arc, back = (self.d / n for n in ('s.safetensors', 'a.safetensors', 'r.safetensors'))
        save_file({'model.diffusion_model.w': torch.tensor([[1.0e6, -2.0e5], [3.0, 0.5]], dtype=torch.float32)},
                  str(src))
        engine.quantize_checkpoint_int8(src, arc, noop, noop)
        engine.dequantize_int8_archive(arc, back, noop, noop)
        self.assertTrue(torch.isfinite(_load(back)['model.diffusion_model.w'].float()).all())


class MetadataInspector(unittest.TestCase):
    def test_layer_rules_render_as_a_table(self):
        md = engine.format_metadata_markdown({
            'layer_rules_json': json.dumps([['model.diffusion_model.*', 0.25], ['a|b`c', 1.0]]),
            'merge_mode': 'Weighted Sum'})
        self.assertIn('| # | Pattern | Multiplier |', md)
        self.assertIn('`model.diffusion_model.*`', md)          # no stray backslashes inside the code span
        self.assertIn('| 1 | `model.diffusion_model.*` | 0.25 |', md)
        self.assertNotIn('layer_rules_json', md)
        self.assertIn('| 2 | `a¦b\'c` | 1 |', md)                # pipe / backtick cannot break the table
        self.assertIn('Weighted Sum', md)

    def test_untrusted_metadata_cannot_inject_markup(self):
        md = engine.format_metadata_markdown({
            'creator': '![x](http://tracker.invalid/p.png) <img src=x onerror=alert(1)> [click](javascript:1)',
            'note': 'line1\nline2 ' + 'z' * 5000})
        self.assertNotIn('![x]', md)
        self.assertNotIn('<img', md)
        self.assertNotIn('](javascript', md)
        self.assertLess(len(md), 3600)
        self.assertEqual(md.count('\n'), 1)                      # one bullet per key; newlines flattened


@unittest.skipUnless(shutil.which('bash') and os.name != 'nt', 'needs bash')
class ShellLauncher(unittest.TestCase):
    """webui.sh: quoted COMMANDLINE_ARGS survive, --doctor/--test are routed, a broken venv is explained."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = Path(self._td.name)
        REPO = ROOT.parent
        shutil.copy(REPO / 'webui.sh', self.d / 'webui.sh')
        (self.d / 'core').mkdir(); (self.d / 'tools').mkdir()
        shutil.copy(ROOT / 'setup_workspace.py', self.d / 'core' / 'setup_workspace.py')
        (self.d / 'tools' / 'check_system.py').write_text('import sys\nsys.exit(0)\n')
        (self.d / 'requirements.txt').write_text('')
        (self.d / 'core' / 'app.py').write_text('import sys\nprint("APP_ARGS=" + repr(sys.argv[1:]))\n')
        (self.d / 'core' / 'doctor.py').write_text('print("DOCTOR_RAN")\n')
        # pre-write the dependency marker so the launcher does not run pip against this machine
        (self.d / '.requirements_hash').write_text(hashlib.sha256(b'').hexdigest() + '\n')

    def tearDown(self):
        self._td.cleanup()

    def run_sh(self, *args, **env):
        e = {**os.environ, 'use_venv': '0', 'COMMANDLINE_ARGS': '', **env}
        r = subprocess.run(['bash', str(self.d / 'webui.sh'), *args], cwd=str(self.d), env=e,
                           capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_quoted_arguments_are_preserved(self):
        rc, out = self.run_sh('--extra', COMMANDLINE_ARGS='--auth "user:my pass" --port 7861 *')
        self.assertEqual(rc, 0, out)
        self.assertIn("APP_ARGS=['--auth', 'user:my pass', '--port', '7861', '*', '--extra']", out)   # no globbing

    def test_no_arguments(self):
        rc, out = self.run_sh()
        self.assertEqual(rc, 0, out)
        self.assertIn('APP_ARGS=[]', out)

    def test_unbalanced_quote_is_a_clear_error(self):
        rc, out = self.run_sh(COMMANDLINE_ARGS='--auth "oops')
        self.assertNotEqual(rc, 0)
        self.assertIn('COMMANDLINE_ARGS', out)

    def test_doctor_flag_runs_the_doctor_not_the_app(self):
        rc, out = self.run_sh('--doctor')
        self.assertIn('DOCTOR_RAN', out)
        self.assertNotIn('APP_ARGS', out)

    def test_broken_venv_is_explained(self):
        (self.d / 'badvenv' / 'bin').mkdir(parents=True)
        (self.d / 'badvenv' / 'bin' / 'activate').write_text('')
        py = self.d / 'badvenv' / 'bin' / 'python'
        py.write_text('#!/bin/sh\nexit 1\n')
        py.chmod(0o755)
        rc, out = self.run_sh(use_venv='1', venv_dir='badvenv')
        self.assertNotEqual(rc, 0)
        self.assertIn('is broken', out)


if __name__ == '__main__':
    unittest.main()
