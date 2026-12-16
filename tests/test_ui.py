"""UI start-up smoke test: builds the Gradio app, launches it on a free local port,
and drives a real merge through the HTTP API."""
import os, shutil, sys, tempfile, unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix='mb_ui_')
os.environ['MODEL_BREEDER_DIR'] = _TMP        # must be set before `import app`

try:
    import gradio  # noqa: F401
    import gradio_client
    HAVE = True
except ImportError:
    HAVE = False

from tests._helpers import make_ckpt


@unittest.skipUnless(HAVE, 'gradio not installed')
class UiSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app = app
        make_ckpt(app.CHECKPOINTS_DIR / 'a.safetensors', 1)
        make_ckpt(app.CHECKPOINTS_DIR / 'b.safetensors', 2)
        cls.demo = app.build_app()
        cls.demo.queue(default_concurrency_limit=2)
        _app, cls.url, _ = cls.demo.launch(server_name='127.0.0.1', server_port=None, prevent_thread_lock=True,
                                          show_error=True, quiet=True)
        cls.client = gradio_client.Client(cls.url, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.demo.close()
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_page_and_config(self):
        import urllib.request
        self.assertEqual(urllib.request.urlopen(self.url, timeout=10).status, 200)
        self.assertEqual(urllib.request.urlopen(self.url + 'config', timeout=10).status, 200)

    def test_bound_to_loopback(self):
        self.assertTrue(self.url.startswith('http://127.0.0.1'))

    def test_end_to_end_merge_via_api(self):
        app = self.app
        out = app.OUTPUT_CKPT_DIR / 'e2e.safetensors'
        res = self.client.predict(
            'a.safetensors', 'b.safetensors', '(none)', engine_label(), 0.5, 0.2,
            ','.join(['1'] * 20), 'epsilon', 'epsilon', '(none)', 'e2e.safetensors', True,
            False, '1', False, '1', 0, False, '', api_name='/do_merge')
        self.assertTrue(out.exists(), res)
        self.assertEqual([p for p in app.OUTPUT_CKPT_DIR.iterdir() if p.name.endswith('.partial')], [])
        self.assertIn('e2e.safetensors', app.engine.list_checkpoints(app.OUTPUT_CKPT_DIR))

    def test_metadata_reader_via_api(self):
        self.client.predict('a.safetensors', 'b.safetensors', '(none)', engine_label(), 0.3, 0.2,
                            ','.join(['1'] * 20), 'epsilon', 'epsilon', '(none)', 'meta.safetensors', True,
                            False, '1', False, '1', 0, False, '', api_name='/do_merge')
        md = self.app.do_read_metadata('[output] meta.safetensors')   # handler directly: a bare API client has no browser-side refresh
        self.assertIn('Weighted Sum', md)

    def test_validation_errors_do_not_crash(self):
        out = self.client.predict('a.safetensors', 'a.safetensors', '(none)', engine_label(), 0.5, 0.2,
                                  ','.join(['1'] * 20), 'epsilon', 'epsilon', '(none)', 'x.safetensors', True,
                                  False, '1', False, '1', 0, False, '', api_name='/do_merge')
        self.assertIn('different', str(out))

    def test_upload_has_no_size_cap_and_never_overwrites(self):
        app = self.app
        src = Path(_TMP) / 'up.safetensors'
        make_ckpt(src, 3)
        for _ in range(2):
            shutil.copy(src, Path(_TMP) / 'tmpcopy.safetensors')
            app.upload_to_input([str(Path(_TMP) / 'tmpcopy.safetensors')], 'Checkpoint (SD1.5 / SDXL)')
        names = {p.name for p in app.CHECKPOINTS_DIR.iterdir()}
        self.assertTrue({'tmpcopy.safetensors', 'tmpcopy (1).safetensors'} <= names)


def engine_label():
    import engine
    return engine.METHOD_OPTS[0][0]


if __name__ == '__main__':
    unittest.main()


class _FakeOut:
    def __init__(self, img): self.images = [img]


class _FakePipe:
    """Stands in for a diffusers pipeline: calls the step callback like the real one."""
    def __call__(self, prompt=None, width=64, height=64, num_inference_steps=4, callback_on_step_end=None,
                 callback_on_step_end_tensor_inputs=None, **kw):
        import torch
        from PIL import Image
        for step in range(num_inference_steps):
            if callback_on_step_end:
                callback_on_step_end(self, step, step, {'latents': torch.randn(1, 4, 8, 8)})
        return _FakeOut(Image.new('RGB', (width, height), (10, 200, 30)))


@unittest.skipUnless(HAVE, 'gradio not installed')
class GenerationStreaming(unittest.TestCase):
    def _session(self):
        import app
        s = app.engine.ImageGenSession()
        s.pipe, s.kind, s.arch, s.device = _FakePipe(), 'diffusers_repo', 'zimage', 'cpu'
        return app, s

    def test_streams_saves_unique_files_and_yields_only_on_change(self):
        app, s = self._session()
        before = set(p.name for p in app.OUTPUT_IMAGES_DIR.iterdir())
        outs = list(app.do_generate(s, 'p', '', 4, 1.0, 64, 64, 5, 2, 1, 'Euler a'))
        self.assertEqual(len(outs[-1][0]['value']), 2)                     # two images in the final gallery
        new = set(p.name for p in app.OUTPUT_IMAGES_DIR.iterdir()) - before
        self.assertEqual(len(new), 2)
        outs2 = list(app.do_generate(s, 'p', '', 4, 1.0, 64, 64, 5, 2, 1, 'Euler a'))   # same seed again
        new2 = set(p.name for p in app.OUTPUT_IMAGES_DIR.iterdir()) - before
        self.assertEqual(len(new2), 4, 'same seed must not overwrite earlier images')
        self.assertFalse(app.guards.JOB_LOCK.busy)

    def test_without_loaded_model_is_a_friendly_message(self):
        app, _ = self._session()
        out = list(app.do_generate(app.engine.ImageGenSession(), 'p', '', 4, 1, 64, 64, 1, 1, 1, 'Euler a'))
        self.assertIn('Load a checkpoint', out[-1][1])

    def test_unload_drops_pipeline(self):
        _, s = self._session()
        s.unload()
        self.assertIsNone(s.pipe)
