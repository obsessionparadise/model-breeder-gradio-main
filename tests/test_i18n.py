"""Language pack integrity (i18n.py + i18n_data.txt)."""
import unittest

import i18n
import settings


def _rows():
    out = []
    for raw in i18n.DATA_FILE.read_text(encoding='utf-8').splitlines():
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        out.append(raw.split(i18n.SEP))
    return out


class I18nTests(unittest.TestCase):
    def test_every_row_has_all_languages(self):
        rows = _rows()
        self.assertGreater(len(rows), 250)
        for r in rows:
            self.assertEqual(len(r), len(i18n._COLUMNS) + 1, r[0])
            self.assertTrue(all(c.strip() for c in r), r[0])

    def test_placeholders_match_english(self):
        for r in _rows():
            for col in r[1:]:
                self.assertEqual(col.count('{}'), r[0].count('{}'), r[0])

    def test_no_duplicate_keys(self):
        keys = [r[0] for r in _rows()]
        self.assertEqual(len(keys), len(set(keys)))

    def test_lock_page_strings_translated(self):
        t = i18n.table()
        for k in i18n.LOCK_KEYS:
            self.assertIn(i18n.norm(k), t, k)

    def test_language_setting_sanitised(self):
        self.assertEqual(settings.DEFAULTS['language'], 'en')
        self.assertEqual(settings.sanitize({'language': 'xx'})['language'], 'en')
        self.assertEqual(settings.sanitize({'language': 'ja'})['language'], 'ja')

    def test_head_scripts_are_safe(self):
        for html in (i18n.head_html(), i18n.lock_script()):
            self.assertIn('mbI18n', html)
            self.assertEqual(html.lower().count('</script'), 1)  # only the closing tag


if __name__ == '__main__':
    unittest.main()


class NumberBoxGuardTests(unittest.TestCase):
    def test_number_boxes_are_normalised_in_head(self):
        html = settings.head_html()
        self.assertIn('never leave them blank, out of range or off-step', html)
        self.assertIn("addEventListener('blur'", html)


class AccentOverrideTests(unittest.TestCase):
    def test_accent_override_reaches_every_level_and_the_gradio_palette(self):
        html = settings.head_html()
        for needle in ('.gradio-container .contain', 'html.dark body .gradio-container .contain', '--primary-', '--slider-color',
                       '--checkbox-background-color-selected', '!important'):
            self.assertIn(needle, html)

    def test_no_hard_coded_indigo_shadows_left_in_theme(self):
        import theme
        self.assertNotIn('rgba(79,70,229', theme.CSS)
