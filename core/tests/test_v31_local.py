"""v3.1: Z-Image / Krea 2 / Anima generate from three local files (model, text encoder, VAE), with the network off."""
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _dit_fixtures as fx
import _part_fixtures as pf
import engine
import local_parts

CASES = (('zimage', 'zimage_turbo', 0.0), ('krea2', 'krea2_turbo', 0.0), ('anima', 'anima', 4.0))


def noop(*_a):
    pass


def no_network(*_a, **_k):
    raise AssertionError('something tried to open a network connection')


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        self.addCleanup(self._t.cleanup)
        self.addCleanup(pf.shrink_te_sizes())

    def tearDown(self):
        for s in list(engine.ImageGenSession._live):
            s.unload()

    def load(self, preset, p, session=None):
        s = session or engine.ImageGenSession()
        s.load('', 'Euler', noop, noop, arch_key=preset, transformer_file=str(p['model']),
               text_encoder_override=str(p['te']), vae_override=str(p['vae']))
        return s

    def image(self, s, cfg=0.0, negative=''):
        out = list(s.generate_stream('a cat', negative, 2, cfg, 64, 64, 1, 1, 1, 'Euler', noop, noop))
        self.assertEqual([k for k, *_ in out], ['image'])
        return out[0][1]


class Generate(Base):
    def test_every_architecture_loads_exact_weights_and_generates_offline(self):
        for arch, preset, cfg in CASES:
            with self.subTest(arch), mock.patch.object(socket.socket, 'connect', no_network):
                p, ref = pf.parts(arch, self.d / arch)
                s = self.load(preset, p)
                mods = {'transformer': 'transformer', 'text_encoder': 'text_encoder', 'vae': 'vae',
                        'adapter': 'text_conditioner'}
                for name, attr in mods.items():
                    if ref[name] is None:
                        continue
                    got = getattr(s.pipe, attr).state_dict()
                    for k, v in ref[name].state_dict().items():
                        self.assertTrue(torch.allclose(got[k].float(), v.float(), atol=2e-2, rtol=2e-2), (arch, name, k))
                self.assertEqual(s.loaded_name, f'{arch}.safetensors')
                self.assertEqual(self.image(s, cfg, 'blurry' if cfg else '').size, (64, 64))
                self.image(s, cfg)                                  # an empty negative prompt works too
                s.unload()
                self.assertIsNone(s.pipe)

    def test_diffusers_named_model_file_all_in_one_file_and_sharded_text_encoder_folder(self):
        p, _ref = pf.parts('zimage', self.d / 'z')
        save_file({k: v.contiguous() for k, v in fx.diffusers_state('zimage').items()}, str(p['model']))
        self.image(self.load('zimage_turbo', p))
        sd = load_file(str(p['model']))
        sd = {'model.diffusion_model.' + k: v for k, v in sd.items()}
        sd['text_encoders.extra.weight'], sd['vae.extra.weight'] = torch.zeros(2), torch.zeros(2)
        save_file(sd, str(p['model']))
        te = load_file(str(p['te']))
        folder = self.d / 'z' / 'shards'
        folder.mkdir()
        keys = sorted(te)
        for i, part in enumerate((keys[::2], keys[1::2])):
            save_file({k: te[k] for k in part}, str(folder / f'model-0000{i + 1}.safetensors'))
        self.image(self.load('zimage_turbo', dict(p, te=folder)))

    def test_krea2_text_only_encoder(self):
        p, _ref = pf.parts('krea2', self.d / 'k')
        sd = {k: v for k, v in load_file(str(p['te'])).items() if not k.startswith('visual.')}
        sd = {k.replace('model.', 'model.language_model.', 1): v for k, v in sd.items()}
        save_file(sd, str(p['te']))
        self.image(self.load('krea2_turbo', p))


class Refusals(Base):
    def test_wrong_or_missing_files_are_refused_and_the_loaded_model_is_kept(self):
        z, _ = pf.parts('zimage', self.d / 'z')
        k, _ = pf.parts('krea2', self.d / 'k')
        s = self.load('zimage_turbo', z)
        keep = s.pipe
        half = self.d / 'half.safetensors'
        half.write_bytes(z['te'].read_bytes()[:40])
        for bad, message in ((dict(z, model=k['model']), 'Z-Image'), (dict(z, te=k['te']), 'text encoder'),
                             (dict(z, vae=k['vae']), 'VAE'), (dict(z, vae=z['te']), 'VAE'),
                             (dict(z, te=half), 'incomplete'), (dict(z, te=self.d / 'no.safetensors'), 'not found'),
                             (dict(z, vae=''), 'three local files')):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load('zimage_turbo', bad, session=s)
            self.assertIs(s.pipe, keep)

    def test_scaled_fp8_is_refused_for_each_of_the_three_files(self):
        p, _ = pf.parts('zimage', self.d / 'z')
        for role in ('model', 'te', 'vae'):
            sd = load_file(str(p[role]))
            sd['some.scale_weight'] = torch.ones(1)
            bad = self.d / f'bad_{role}.safetensors'
            save_file(sd, str(bad))
            with self.subTest(role), self.assertRaisesRegex(ValueError, 'quantis'):
                self.load('zimage_turbo', dict(p, **{role: bad}))

    def test_a_file_with_a_tensor_missing_names_the_problem(self):
        p, _ = pf.parts('zimage', self.d / 'z')
        sd = load_file(str(p['te']))
        del sd['model.layers.2.mlp.up_proj.weight']
        save_file(sd, str(p['te']))
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.load('zimage_turbo', p)

    def test_stop_cancels_loading(self):
        import guards
        p, _ = pf.parts('zimage', self.d / 'z')
        token = guards.CancelToken()
        token.cancel()
        with self.assertRaises(guards.OperationCancelled):
            local_parts.build_pipeline('zimage_turbo', p['model'], p['te'], p['vae'], torch.float32, noop, noop, token)


class AppControls(Base):
    def test_pickers_only_offer_matching_local_files(self):
        import app
        dirs = {n: self.d / n for n in ('ck', 'te', 'vae', 'other')}
        for f in dirs.values():
            f.mkdir()
        z, _ = pf.parts('zimage', self.d / 'z')
        k, _ = pf.parts('krea2', self.d / 'k')
        z['model'].rename(dirs['ck'] / 'z_model.safetensors')
        k['model'].rename(dirs['ck'] / 'k_model.safetensors')
        z['te'].rename(dirs['te'] / 'z_te.safetensors')
        k['te'].rename(dirs['other'] / 'k_te.safetensors')
        z['vae'].rename(dirs['vae'] / 'ae.safetensors')
        k['vae'].rename(dirs['vae'] / 'qwen_image_vae.safetensors')
        with mock.patch.multiple(app, CHECKPOINTS_DIR=dirs['ck'], OUTPUT_CKPT_DIR=dirs['ck'],
                                 TEXT_ENCODERS_DIR=dirs['te'], VAE_DIR=dirs['vae'], OTHER_DIR=dirs['other'],
                                 _PART_PREFIXES=(('[input] ', dirs['ck']), ('[other] ', dirs['other'])),
                                 refresh_all_dropdowns=lambda: (None, None, None,
                                                                ['k_model.safetensors', 'z_model.safetensors'])):
            self.assertEqual(app.transformer_file_choices('zimage_turbo'), ['z_model.safetensors'])
            self.assertEqual(app.part_file_choices('zimage_turbo', 'te'), ['z_te.safetensors'])
            self.assertEqual(app.part_file_choices('krea2_turbo', 'te'), ['[other] k_te.safetensors'])
            self.assertEqual(app.part_file_choices('zimage_turbo', 'vae'), ['ae.safetensors'])
            self.assertEqual(app.part_file_choices('krea2_turbo', 'vae'), ['qwen_image_vae.safetensors'])
            model, te, vae = app.on_transformer_choices('krea2_turbo', 'z_model.safetensors', None, None)
            self.assertEqual((model['value'], te['value'], vae['value']),
                             ('k_model.safetensors', '[other] k_te.safetensors', 'qwen_image_vae.safetensors'))
            typed = f'"{dirs["vae"] / "ae.safetensors"}"'             # Windows "Copy as path"
            self.assertEqual(app.on_transformer_choices('zimage_turbo', None, None, typed)[2]['value'], typed)
            self.assertEqual(app._resolve_part(typed, dirs['vae']), dirs['vae'] / 'ae.safetensors')
            self.assertEqual(app._resolve_part('[other] k_te.safetensors', dirs['te']), dirs['other'] / 'k_te.safetensors')
            self.assertFalse(any(u['visible'] for u in app.on_transformer_choices('sdxl')))

    def test_library_and_hub_know_text_encoders(self):
        import app
        p, _ = pf.parts('anima', self.d / 'a')
        self.assertEqual(app._classify_upload(p['te']), app.TEXT_ENCODERS_DIR)
        self.assertEqual(app._classify_upload(p['vae']), app.VAE_DIR)
        self.assertEqual(app._hub_classify(p['te']), 'te')
        self.assertEqual(app.HUB_DESTINATIONS['Text encoder'], 'te')
        self.assertIn('te', app.LIB_AREAS)


if __name__ == '__main__':
    unittest.main()
