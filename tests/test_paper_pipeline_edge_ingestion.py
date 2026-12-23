"""Bug hunt: one void or unclosed tag inside <noscript>/<template> hid the rest of the page."""
import unittest

from neuron_workbench.ingestion import _VisibleTextParser

RESULT = "The trial enrolled 120 patients and reduced mortality by 12%."


def visible(page):
    parser = _VisibleTextParser()
    parser.feed(page)
    return parser.visible_text(), parser.page_title()


class HiddenElementTests(unittest.TestCase):
    def test_tracking_pixel_in_noscript_does_not_hide_the_page(self):
        text, title = visible(
            '<html><head><title>Trial results</title>'
            '<noscript><link rel="stylesheet" href="/nojs.css"></noscript></head>'
            '<body><noscript><img height="1" width="1" src="https://px.example/p.gif"></noscript>'
            f'<p>{RESULT}</p></body></html>')
        self.assertEqual((text, title), (RESULT, "Trial results"))

    def test_unclosed_paragraph_in_noscript_does_not_hide_the_page(self):
        text, _ = visible(f'<p>Intro.</p><noscript><p>Please enable JavaScript</noscript><p>{RESULT}</p>')
        self.assertEqual(text, f"Intro.\n{RESULT}")

    def test_nested_hidden_elements_stay_hidden(self):
        text, _ = visible(f'<template><template><b>x</b></template>hidden</template><p>{RESULT}</p>'
                          '<script>var a = "<p>no</p>";</script>')
        self.assertEqual(text, RESULT)


if __name__ == "__main__":
    unittest.main()
