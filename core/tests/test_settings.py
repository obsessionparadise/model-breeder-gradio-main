import json
import tempfile
import unittest
from pathlib import Path

import settings
import ui_parts


class SettingsTests(unittest.TestCase):
    def test_defaults_roundtrip(self):
        self.assertEqual(settings.sanitize({}), settings.DEFAULTS)
        self.assertEqual(settings.sanitize(json.dumps(settings.DEFAULTS)), settings.DEFAULTS)

    def test_rejects_junk(self):
        s = settings.sanitize({'theme': 'Neon', 'accent': 'x', 'custom_accent': 'red;}body{display:none',
                               'header': ['RAM', 'evil'], 'reduce_motion': 'yes', 'bogus': 1})
        self.assertEqual(s['theme'], 'System')
        self.assertEqual(s['accent'], 'Indigo')
        self.assertEqual(s['custom_accent'], settings.DEFAULTS['custom_accent'])
        self.assertEqual(s['header'], ['RAM'])
        self.assertIs(s['reduce_motion'], False)
        self.assertNotIn('bogus', s)
        self.assertEqual(settings.sanitize('not json'), settings.DEFAULTS)
        self.assertEqual(settings.sanitize([1]), settings.DEFAULTS)

    def test_valid_values_kept(self):
        s = settings.sanitize({'theme': 'Dark', 'accent': 'Custom', 'custom_accent': '#abcdef', 'shape': 'Round',
                               'header': [], 'splash': False})
        self.assertEqual((s['theme'], s['custom_accent'], s['shape'], s['header'], s['splash']),
                         ('Dark', '#ABCDEF', 'Round', [], False))

    def test_save_load_and_bad_dir(self):
        d = Path(tempfile.mkdtemp())
        settings.save(d, {'theme': 'Light'})
        self.assertEqual(settings.load(d)['theme'], 'Light')
        (d / settings.FILE_NAME).write_text('{broken')
        self.assertEqual(settings.load(d), settings.DEFAULTS)
        settings.save('/proc/definitely/not/writable', {'theme': 'Dark'})   # must not raise

    def test_head_script_embeds_valid_json(self):
        h = settings.head_html()
        self.assertIn('window.mbSettings', h)
        self.assertNotIn('__DEFAULTS__', h)

    def test_chips_are_tagged(self):
        html = ui_parts.status_chips_html()
        self.assertIn('data-chip="status"', html)
        self.assertIn('data-chip="ram"', html)

    def test_motion_css_is_present_short_and_switchable(self):
        import re
        import theme
        css = theme.CSS
        for k in ('mbRise', 'mbDrop', 'mbPop', 'mbSlideIn', 'mbCheck'):
            self.assertIn('@keyframes ' + k, css)
        self.assertIn('prefers-reduced-motion', css)                       # system setting still wins
        block = css[css.index('Small motion'):]
        for ms in re.findall(r'\.(\d+)s var\(--mb-ease\)', block):       # every duration here stays under 300 ms
            self.assertLessEqual(float('0.' + ms), 0.3)
        self.assertIn('animation-duration:.001ms!important', settings.head_html().replace(' ', ''))   # in-app switch too

    def test_layout_script_unsticks_tall_columns_and_follows_logs_only_at_bottom(self):
        js = settings.head_html()
        self.assertIn('mb-unstick', js)
        self.assertIn('.mb-log textarea', js)
        import theme
        self.assertIn('.mb-sticky.mb-unstick { position: static; }', theme.CSS)

    def test_dropdown_css_pins_width(self):
        import theme
        self.assertIn('div:has(> ul.option-list) { min-width: 0', theme.CSS)


if __name__ == '__main__':
    unittest.main()


class DropdownCssRegression(unittest.TestCase):
    """Selected highlight must fit inside the list; empty lists must render nothing."""

    def test_item_fits_and_empty_hidden(self):
        import theme
        css = theme.CSS if hasattr(theme, "CSS") else open(theme.__file__, encoding="utf-8").read()
        self.assertIn("box-sizing: border-box !important; width: auto !important", css)
        self.assertIn("ul.option-list:not(:has(> li))", css)
        self.assertIn("display: none !important", css)

