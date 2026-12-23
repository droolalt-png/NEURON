"""Bug hunt: the Level 1 quote check must match whole words and every dash form."""
import unittest

from neuron_workbench.models import (AuditOutput, AuditResult, AuditStatus, Claim, Evidence, Provenance,
                                     ResearchOutput, Source)
from neuron_workbench.quote_check import check_quotes, quote_in_source


def run_check(quotation, text, statement):
    source = Source(source_id="S001", title="T", content=text,
                    provenance=Provenance(content_hash="x", url="https://example.org"))
    research = ResearchOutput(
        evidence=[Evidence(evidence_id="E001", source_id="S001", quotation=quotation)],
        claims=[Claim(claim_id="C001", statement=statement, source_ids=["S001"],
                      evidence_ids=["E001"], confidence=0.9)])
    audit = AuditOutput(results=[AuditResult(claim_id="C001", status=AuditStatus.PASS, rationale="ok")])
    return check_quotes(research, [source], audit)[0].results[0].status


class QuoteWordBoundaryTests(unittest.TestCase):
    def test_quote_cut_from_inside_a_negating_word_is_not_found(self):
        # The source says the opposite of the quote; only a substring of a longer word matches.
        text = "The drug was ineffective in reducing pain in all 40 patients."
        self.assertFalse(quote_in_source("effective in reducing pain", text))
        text = "The method gave a nonsignificant improvement in accuracy (p = 0.4)."
        self.assertFalse(quote_in_source("significant improvement in accuracy", text))

    def test_verifier_pass_on_a_reversed_quote_becomes_fail(self):
        status = run_check("effective in reducing pain",
                           "The drug was ineffective in reducing pain in all 40 patients.",
                           "The drug was effective in reducing pain.")
        self.assertEqual(status, AuditStatus.FAIL)

    def test_whole_word_quotes_and_ellipsis_fragments_still_match(self):
        text = "The drug was ineffective in reducing pain, but effective in reducing pain scores at 6 weeks."
        self.assertTrue(quote_in_source("effective in reducing pain", text))
        self.assertTrue(quote_in_source("The drug was ... reducing pain scores", text))
        self.assertTrue(quote_in_source("(p = 0.4).", "a nonsignificant gain (p = 0.4)."))
        self.assertFalse(quote_in_source("drug was ineffective in reducing pai", text))


class QuoteDashTests(unittest.TestCase):
    def test_unicode_hyphen_in_source_matches_ascii_hyphen_in_quote(self):
        # Europe PMC / Wiley abstracts use U+2010 HYPHEN; NFKC maps U+2011 to it too.
        for dash in ("‐", "‑", "‒", "―"):
            text = f"We enrolled 120 non{dash}small cell lung cancer patients."
            self.assertTrue(quote_in_source("non-small cell lung cancer patients", text), hex(ord(dash)))
            self.assertEqual(run_check("120 non-small cell lung cancer patients", text,
                                       "120 NSCLC patients were enrolled."), AuditStatus.PASS)


if __name__ == "__main__":
    unittest.main()
