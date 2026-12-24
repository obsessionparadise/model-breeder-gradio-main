"""Tests for the redesigned UI's pure renderers and handler adapters."""
import os, tempfile, unittest

_TMP = tempfile.mkdtemp(prefix='mb_parts_')
os.environ['MODEL_BREEDER_DIR'] = _TMP

import ui_parts as ui


class RendererTests(unittest.TestCase):
    def test_progress_states(self):
        self.assertEqual(ui.progress_html(0, '', 'idle'), '')
        run = ui.progress_html(42.4, 'Merging tensors', 'running')
        self.assertIn('mb-prog-running', run); self.assertIn('42%', run); self.assertIn('data-pct="42.4"', run)
        done = ui.progress_html(10, '✓ Merge complete: x.safetensors', 'done')
        self.assertIn('data-pct="100.0"', done); self.assertEqual(done.count('✓'), 1)   # icon not doubled
        self.assertIn('mb-prog-notice', ui.progress_html(0, '⚠ Pick a model', 'notice'))
        self.assertNotIn('mb-dna', ui.progress_html(0, 'msg', 'notice'))

    def test_everything_user_controlled_is_escaped(self):
        evil = '<script>alert(1)</script>'
        for out in (ui.progress_html(1, evil, 'running'), ui.library_html([(evil, evil, [(evil, 5)])]),
                    ui.pill_list_html(evil, [evil], evil), ui.model_status_html(evil, 'ok'),
                    ui.block_weights_html(None, evil)):
            self.assertNotIn('<script>', out)

    def test_block_weight_chart(self):
        self.assertEqual(ui.block_weights_html([1.0] * 20).count('mb-bw-col'), 20)
        self.assertIn('mb-bw-neg', ui.block_weights_html([-1.0] + [0.5] * 19))
        self.assertIn('mb-bw-error', ui.block_weights_html(None, 'bad'))
        self.assertEqual(ui.block_weights_html([1.0] * 5), '')

    def test_library_truncation_and_empty_states(self):
        out = ui.library_html([('Images', 'none yet', [('a.png', 10_000_000)], 30), ('LoRAs', 'No LoRAs yet.', [], 0)])
        self.assertIn('and 29 more', out); self.assertIn('No LoRAs yet.', out); self.assertIn('10 MB', out)

    def test_size_formatting(self):
        self.assertEqual(ui.fmt_size(2_130_000_000), '2.13 GB')
        self.assertEqual(ui.fmt_size(4_500_000), '4.5 MB')

    def test_log_helpers(self):
        self.assertEqual(ui.last_meaningful_line('a\n\n  b  \n'), 'b')
        self.assertTrue(ui.last_meaningful_line('x' * 500).endswith('…'))
        self.assertEqual(ui.classify_log('...\n✓ done'), 'ok')
        self.assertEqual(ui.classify_log('Traceback (most recent call last)\nX'), 'error')

    def test_status_chips_render(self):
        self.assertIn('mb-chip', ui.status_chips_html())


class AppLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app = app

    def test_method_change_shows_only_relevant_controls(self):
        app, engine = self.app, self.app.engine
        label = {m: l for l, m in engine.METHOD_OPTS}
        c, beta, seed, help_, bw, ratio = app.on_method_change(label[0])        # weighted sum
        self.assertFalse(c['visible']); self.assertFalse(beta['visible']); self.assertFalse(seed['visible'])
        self.assertTrue(bw['visible']); self.assertFalse(ratio['visible'])
        c, beta, *_ = app.on_method_change(label[1])                            # add difference needs C
        self.assertTrue(c['visible']); self.assertFalse(beta['visible'])
        c, beta, seed, _h, bw, ratio = app.on_method_change(label[4])           # sum twice
        self.assertTrue(c['visible'] and beta['visible']); self.assertFalse(bw['visible']); self.assertTrue(ratio['visible'])
        _c, beta, seed, *_ = app.on_method_change(label[6])                     # DARE
        self.assertTrue(beta['visible'] and seed['visible'])

    def test_caption_logic(self):
        j = self.app._job_caption
        self.assertEqual(j('', 0, True), ('running', 'Starting…'))
        self.assertEqual(j('a\n✓ Merge complete: x\nPer-category summary: {}', 100, False),
                         ('done', '✓ Merge complete: x'))                      # not the internal summary line
        self.assertEqual(j('Select both models.', 0, False)[0], 'notice')
        self.assertEqual(j('log\n⚠ boom', 0, False)[0], 'error')
        self.assertEqual(j('x\n⏹ Cancelled — stopped', 0, False)[0], 'notice')

    def test_adapter_converts_progress_and_labels_button(self):
        app = self.app
        outs = list(app.do_merge('', '', '(none)', app.engine.METHOD_OPTS[0][0], 0.5, 0.2, '1', 'epsilon',
                                 'epsilon', '(none)', '', True, False, '1', False, '1', 0))
        log, prog, token, btn = outs[-1]
        self.assertIn('mb-prog-notice', prog); self.assertIn('Select both', log)

    def test_easy_layer_target_writes_editable_rules(self):
        app = self.app
        rules = app.add_easy_layer_target('', 'Main composition — middle block', 0.7)
        self.assertEqual(rules, 'model.diffusion_model.middle_block.* = 0.7')
        rules = app.add_easy_layer_target(rules, 'Prompt understanding — text encoder', 0)
        self.assertIn('cond_stage_model.* = 0', rules)
        self.assertIn('conditioner.* = 0', rules)
        self.assertEqual(app.add_easy_layer_target('keep', 'Unknown', 1), 'keep')

    def test_library_view_lists_files_and_handles_empty(self):
        html_ = self.app.library_view()
        self.assertIn('Checkpoints', html_); self.assertIn('Your merges', html_)

    def test_auto_output_names_never_collide(self):
        from pathlib import Path
        app = self.app
        d = Path(_TMP) / 'names'; d.mkdir()
        a = app._auto_out(d, '', 'x__y'); a.write_bytes(b'1')
        b = app._auto_out(d, '', 'x__y')
        self.assertNotEqual(a, b); self.assertEqual(b.name, 'x__y (1).safetensors')
        self.assertEqual(app._auto_out(d, 'My Name', 'ignored').name, 'My Name.safetensors')


if __name__ == '__main__':
    unittest.main()
