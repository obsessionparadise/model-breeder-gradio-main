import unittest

import engine
import app


class UserPresets(unittest.TestCase):
    def test_new_presets_present_and_valid(self):
        for name in ('Anatomy Focus (IN03-IN08 + MID + OUT00-OUT03)', 'Face & Skin (OUT00-OUT04)'):
            self.assertIn(name, engine.CKPT_RECIPES)
        n = [k for k in engine.CKPT_RECIPES if k.startswith('Illustrious') or k.startswith('Ultimate')]
        self.assertEqual(len(n), 7)
        for k, v in engine.CKPT_RECIPES.items():
            vec, err = engine.parse_bw(v)
            self.assertIsNone(err, k)
            self.assertEqual(len(vec), 20, k)

    def test_exact_values(self):
        r = engine.CKPT_RECIPES
        self.assertEqual(r['Anatomy Focus (IN03-IN08 + MID + OUT00-OUT03)'].split(',').count('1'), 12)
        self.assertEqual(r['Face & Skin (OUT00-OUT04)'], '0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0')
        v = [x for k, x in r.items() if k.startswith('Ultimate Detail')][0]
        self.assertTrue(v.startswith('0.65,0.55,0.48') and v.endswith('0.86,0.88'))

    def test_custom_last_and_unique_names(self):
        self.assertEqual(list(engine.CKPT_RECIPES)[-1], engine._CUSTOM)

    def test_descriptions_cover_every_non_custom_preset(self):
        for k in engine.CKPT_RECIPES:
            if k != engine._CUSTOM:
                self.assertIn(k, engine.CKPT_RECIPE_DESCS, k)
        for k in engine.CKPT_RECIPE_DESCS:
            self.assertIn(k, engine.CKPT_RECIPES)

    def test_note_html_escapes(self):
        self.assertEqual(app.preset_note_html({'a': '<b>x</b> & y'}, 'a'),
                         '<div class="mb-preset-note">&lt;b&gt;x&lt;/b&gt; &amp; y</div>')
        self.assertEqual(app.preset_note_html({'a': 'x'}, engine._CUSTOM), '')
