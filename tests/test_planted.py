"""The planted-claims check: how many bad claims plain code stops, on a fixed labelled set."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from neuron_workbench.planted import KINDS, main, measure

HERE = Path(__file__).resolve()
CLAIMS = next(path for path in (HERE.parents[1] / "examples" / "planted_claims.json",                # public repo
                                HERE.parents[2] / "public" / "files" / "examples" / "planted_claims.json")
              if path.is_file())


class PlantedClaimsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(CLAIMS.read_text(encoding="utf-8"))
        cls.result = measure(cls.data)

    def test_the_set_is_balanced_and_every_label_is_known(self):
        kinds = [claim["kind"] for claim in self.data["claims"]]
        self.assertEqual(kinds.count("faithful"), 24)
        self.assertEqual(len(kinds), 48)
        self.assertEqual(set(kinds), {"faithful", *KINDS})
        self.assertEqual(len({claim["id"] for claim in self.data["claims"]}), 48)

    def test_quotes_are_present_or_absent_as_labelled(self):
        for claim in self.data["claims"]:
            for quote in claim["quotes"]:
                with self.subTest(claim["id"]):
                    self.assertEqual(quote in self.data["passages"][claim["passage"]],
                                     claim["kind"] not in ("invented quote", "number changed in the quote"))

    def test_every_claim_gets_one_outcome_and_a_reason_when_stopped(self):
        self.assertEqual([item["id"] for item in self.result], [claim["id"] for claim in self.data["claims"]])
        self.assertTrue(all(item["reason"] for item in self.result if item["stopped"]))

    def test_no_missing_quote_ever_gets_through(self):
        for item in self.result:
            if item["kind"] in ("invented quote", "number changed in the quote"):
                self.assertTrue(item["stopped"], item)

    def test_the_command_prints_counts_misses_and_limits(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main([str(CLAIMS)]), 0)
        text = out.getvalue()
        bad = [item for item in self.result if item["kind"] != "faithful"]
        good = [item for item in self.result if item["kind"] == "faithful"]
        self.assertIn(f"Bad claims stopped: {sum(i['stopped'] for i in bad)} of 24", text)
        self.assertIn(f"Good claims wrongly stopped: {sum(i['stopped'] for i in good)} of 24", text)
        for item in self.result:
            if item["stopped"] == (item["kind"] == "faithful"):   # every mistake is named
                self.assertIn(item["id"], text)
        self.assertIn("No AI model", text)

    def test_missing_or_broken_file_gives_one_line(self):
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "x.json"
            broken.write_text("{", encoding="utf-8")
            for path in (Path(folder) / "none.json", broken):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(main([str(path)]), 1)
                self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
