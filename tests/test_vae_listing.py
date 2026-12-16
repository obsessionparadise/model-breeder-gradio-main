import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

import engine
from tests._helpers import make_ckpt


def _vae(path, extra=None, prefix=''):
    sd = {prefix + f'encoder.down.{i}.weight': torch.zeros(2) for i in range(20)}
    sd.update({prefix + f'decoder.up.{i}.weight': torch.zeros(2) for i in range(20)})
    sd[prefix + 'quant_conv.weight'] = torch.zeros(8, 8, 1, 1)
    sd.update(extra or {})
    save_file(sd, str(path))


class VaeListing(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_plain_vae_without_vae_in_name(self):
        _vae(self.d / 'kl-f8-anime2.safetensors')
        self.assertEqual(engine.list_vaes(self.d), ['kl-f8-anime2.safetensors'])

    def test_vae_with_stray_keys(self):
        _vae(self.d / 'anime.safetensors', {f'loss.d{i}': torch.zeros(1) for i in range(1)} | {'model_ema.decay': torch.zeros(())})
        self.assertIn('anime.safetensors', engine.list_vaes(self.d))
        self.assertTrue(engine.is_vae_file(self.d / 'anime.safetensors'))

    def test_prefixed_vae(self):
        _vae(self.d / 'x.safetensors', prefix='first_stage_model.')
        self.assertEqual(engine.list_vaes(self.d), ['x.safetensors'])

    def test_pickle_and_uppercase_extensions(self):
        torch.save({'encoder.w': torch.zeros(1)}, self.d / 'old.pt')
        _vae(self.d / 'UP.SafeTensors')
        self.assertEqual(engine.list_vaes(self.d), ['old.pt', 'UP.SafeTensors'])

    def test_checkpoint_and_lora_not_listed_as_vae(self):
        make_ckpt(self.d / 'ck.safetensors')
        save_file({'lora_unet_x.lora_down.weight': torch.zeros(2, 2)}, str(self.d / 'l.safetensors'))
        self.assertEqual(engine.list_vaes(self.d), [])

    def test_checkpoints_folder_hides_such_vae(self):
        _vae(self.d / 'anime.safetensors', {'model_ema.decay': torch.zeros(())})
        self.assertEqual(engine.list_checkpoints(self.d), [])

    def test_bake_skips_stray_keys(self):
        make_ckpt(self.d / 'c.safetensors', with_vae=False)
        torch.save({'encoder.a.weight': torch.ones(2), 'decoder.b.weight': torch.ones(2), 'loss.x': torch.ones(1)}, self.d / 'v.pt')
        engine.bake_vae(self.d / 'c.safetensors', self.d / 'v.pt', self.d / 'o.safetensors', False, False, lambda p: None, lambda m: None)
        from safetensors import safe_open
        keys = list(safe_open(str(self.d / 'o.safetensors'), 'pt').keys())
        self.assertIn('first_stage_model.encoder.a.weight', keys)
        self.assertFalse([k for k in keys if 'loss' in k])



if __name__ == '__main__':
    unittest.main()
