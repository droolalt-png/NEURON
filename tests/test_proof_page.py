"""The proof page: one saved run as one HTML file, every claim beside the text it rests on."""
import contextlib
import hashlib
import io
import json
import re
import tempfile
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path

from neuron_workbench.offline import run_offline
from neuron_workbench.proof_page import locate, main, render

TEXT = "Intro line. Accuracy may reach 81.2% in trials. Cost fell. Accuracy may reach 81.2% in trials."


class _Page(HTMLParser):
    """Tags, and the text of every element that carries data-e (a highlight)."""

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.tags, self.marks, self.open, self.text = [], [], None, ""
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag == "mark":
            self.open = [dict(attrs)["data-e"].split(), ""]

    def handle_endtag(self, tag):
        if tag == "mark":
            self.marks.append(self.open)
            self.open = None

    def handle_data(self, data):
        self.text += data
        if self.open is not None:
            self.open[1] += data

    def marked(self, evidence_id):
        return "".join(text for ids, text in self.marks if evidence_id in ids)


class ProofPageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_folder(self, *, text=TEXT, quotes=("Accuracy may reach 81.2% in trials.",), statuses=("PASS",),
                   statement="Accuracy may reach 81.2%.", rationale="Supported.", status="COMPLETED",
                   model="qwen2.5:7b", question="How accurate?", title="A paper", skip=(), **extra):
        folder = self.root / "runs" / "RUN-1"
        folder.mkdir(parents=True)
        evidence = [{"evidence_id": f"E{n}", "source_id": "S1", "quotation": q} for n, q in enumerate(quotes, 1)]
        files = {
            "run.json": {"run_id": "RUN-1", "status": status, "error": extra.pop("error", None),
                         "started_at": "2026-12-23T00:00:00Z"},
            "task.json": {"question": question},
            "sources.json": [{"source_id": "S1", "title": title, "content": text, "provenance": {
                "content_hash": hashlib.sha256(text.encode()).hexdigest()}}],
            "harness.json": {"harness_id": "H-1", "components": {
                "researcher_model": {"model": model}, "verifier_model": {"model": model},
                "settings": {"injection_gate": False, "lean_checker": False}}},
            "evidence.json": evidence,
            "claims.json": [{"claim_id": f"C{n}", "statement": statement, "source_ids": ["S1"],
                             "evidence_ids": [e["evidence_id"] for e in evidence], "confidence": 0.5}
                            for n in range(1, len(statuses) + 1)],
            "audit.json": {"results": [{"claim_id": f"C{n}", "status": s, "rationale": rationale,
                                        "contradictory_evidence_ids": []} for n, s in enumerate(statuses, 1)]},
            **extra.pop("files", {})}
        for name, value in files.items():
            if name not in skip:
                (folder / name).write_text(json.dumps(value), encoding="utf-8")
        return folder

    def test_quote_is_highlighted_and_every_claim_is_listed_with_its_verdict(self):
        page = _Page(render(self.run_folder(statuses=("FAIL", "PASS", "UNCERTAIN"))))
        self.assertEqual(page.marked("E1"), "Accuracy may reach 81.2% in trials.")
        for expected in ("How accurate?", "1 passed", "1 failed", "1 uncertain", "Supported.", "qwen2.5:7b"):
            self.assertIn(expected, page.text)
        self.assertLess(page.text.index("C1"), page.text.index("C2"))   # original order, failures not hidden

    def test_the_whole_source_is_kept_word_for_word_around_the_highlights(self):
        page = _Page(render(self.run_folder(quotes=("Accuracy may reach 81.2%", "may reach 81.2% in trials."))))
        self.assertIn(TEXT, page.text)
        self.assertEqual(page.marked("E1"), "Accuracy may reach 81.2%")   # overlapping quotes both stay whole
        self.assertEqual(page.marked("E2"), "may reach 81.2% in trials.")

    def test_a_quote_that_is_not_there_is_reported_and_never_approximated(self):
        page = _Page(render(self.run_folder(quotes=("Accuracy may reach 99.9% in trials.",), statuses=("FAIL",))))
        self.assertEqual(page.marks, [])
        self.assertIn("Not found in the source", page.text)

    def test_short_quote_is_not_called_missing(self):
        page = _Page(render(self.run_folder(quotes=("Cost fell",), statuses=("FAIL",))))
        self.assertIn("too short", page.text)
        self.assertNotIn("Not found in the source", page.text)

    def test_repeated_sentence_uses_the_cited_sentence_id(self):
        second = TEXT.rindex("Accuracy")
        folder = self.run_folder(files={
            "sentence_index.json": [{"source_id": "S1", "sentences": [
                {"sentence_id": "s4", "start": second, "end": len(TEXT), "text": TEXT[second:]}]}],
            "sentence_research.json": {"evidence": [
                {"evidence_id": "E1", "source_id": "S1", "sentence_ids": ["s4"]}], "claims": []}})
        html = render(folder)
        self.assertEqual(len(_Page(html).marks), 1)
        self.assertLess(html.index("Cost fell."), html.index("<mark"))

    def test_an_index_that_disagrees_with_the_text_is_not_trusted(self):
        folder = self.run_folder(files={
            "sentence_index.json": [{"source_id": "S1", "sentences": [
                {"sentence_id": "s1", "start": 0, "end": 11, "text": "Something else"}]}],
            "sentence_research.json": {"evidence": [
                {"evidence_id": "E1", "source_id": "S1", "sentence_ids": ["s1"]}], "claims": []}})
        self.assertEqual(_Page(render(folder)).marked("E1"), "Accuracy may reach 81.2% in trials.")

    def test_locate_never_points_inside_a_longer_word(self):
        self.assertIsNone(locate("effective in all mice", "It was ineffective in all mice."))
        text = "It was ineffective in all mice. It was effective in all mice."
        start, end = locate("effective in all mice", text)
        self.assertEqual((text[start:end], start), ("effective in all mice", text.rindex("effective")))

    def test_paper_text_cannot_become_markup_or_load_anything(self):
        bad = '<script>alert(1)</script><img src=x onerror=alert(1)> "quoted" & more words'
        page = _Page(render(self.run_folder(text=bad, quotes=(bad,), statement=bad, rationale=bad,
                                            question=bad, title=bad)))
        tags = [tag for tag, _ in page.tags]
        self.assertEqual(tags.count("script"), 1)
        self.assertNotIn("img", tags)
        self.assertEqual(page.marked("E1"), bad)
        for _, attrs in page.tags:
            self.assertFalse({"src", "href", "onerror", "onclick"} & set(attrs))
        policy = next(a["content"] for t, a in page.tags if t == "meta" and "http-equiv" in a)
        self.assertIn("default-src 'none'", policy)
        self.assertNotIn("unsafe-inline", policy)

    def test_policy_hashes_match_the_page_script_and_style(self):
        import base64
        html = render(self.run_folder())
        for tag in ("script", "style"):
            body = re.search(rf"<{tag}>(.*?)</{tag}>", html, re.S).group(1)
            digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
            self.assertIn(f"'sha256-{digest}'", html)

    def test_hidden_characters_are_shown(self):
        page = _Page(render(self.run_folder(text="Accuracy\u202e may reach 81.2% in\u200b trials.",
                                            quotes=("Accuracy may reach ninety percent",))))
        self.assertIn("[U+202E]", page.text)
        self.assertIn("[U+200B]", page.text)
        self.assertNotIn("\u202e", page.text)

    def test_stand_in_models_and_the_limits_of_a_pass_are_stated(self):
        self.assertIn("No AI judged", _Page(render(self.run_folder(model="offline-stand-in"))).text)
        text = _Page(render(self.root / "runs" / "RUN-1")).text
        self.assertIn("does not mean the finding is true", text)
        self.assertIn("contains the full text", text)

    def test_failed_run_without_claims_or_audit_still_renders(self):
        text = _Page(render(self.run_folder(
            status="FAILED", error="model timed out", skip=("claims.json", "evidence.json", "audit.json")))).text
        self.assertIn("model timed out", text)
        self.assertIn("No claims were saved", text)

    def test_claim_without_a_verdict_is_not_shown_as_passed(self):
        text = _Page(render(self.run_folder(skip=("audit.json",)))).text
        self.assertIn("0 passed", text)
        self.assertIn("NO VERDICT", text)

    def test_changed_source_text_is_called_out(self):
        folder = self.run_folder()
        sources = json.loads((folder / "sources.json").read_text())
        sources[0]["content"] += " Added later."
        (folder / "sources.json").write_text(json.dumps(sources))
        self.assertIn("does not match its saved hash", _Page(render(folder)).text)

    def test_command_writes_one_file_and_leaves_the_run_records_alone(self):
        (self.root / "prompts").mkdir()
        for role in ("researcher", "verifier"):
            (self.root / "prompts" / f"{role}.md").write_text(role, encoding="utf-8")
        paper = self.root / "paper.txt"
        paper.write_text("Dr. Lee ran 100 trials. Accuracy was 81.2% across all trials.", encoding="utf-8")
        run = run_offline("What accuracy was measured?", [paper], self.root)
        folder = self.root / "runs" / run.run_id
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--root", str(self.root)]), 0)   # no run named: the newest one
        page = folder / "proof.html"
        self.assertIn(str(page.resolve()), out.getvalue())   # Windows may hand out a short temp path
        self.assertEqual(_Page(page.read_text(encoding="utf-8")).marked("E1"),
                         "Accuracy was 81.2% across all trials.")
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir() if p != page}, before)

    def test_each_part_of_a_shortened_quote_is_whole_words_and_the_span_is_the_tightest(self):
        text = ("Accuracy improved but was ineffective in all mice. "
                "Accuracy improved and was effective in all mice.")
        start, end = locate("Accuracy improved ... effective in all mice", text)
        self.assertEqual(text[start:end], "Accuracy improved and was effective in all mice")
        self.assertIsNone(locate("Accuracy improved ... effective in all mice", text[:50]))

    def test_a_later_tighter_place_beats_an_earlier_loose_one(self):
        text = ("Accuracy improved. " + "Much else was discussed. " * 20 + "It was effective in all mice. "
                "Accuracy improved and was effective in all mice.")
        start, end = locate("Accuracy improved ... effective in all mice", text)
        self.assertEqual(text[start:end], "Accuracy improved and was effective in all mice")

    def test_a_shortened_quote_in_a_long_paper_is_found_quickly(self):
        text = "The Model was run again. " * 20000 + "It then reached  High accuracy overall."
        began = time.perf_counter()
        start, end = locate("the model ... reached high accuracy", text)
        self.assertLess(time.perf_counter() - began, 5)   # 500 KB; the old search needed minutes
        self.assertEqual(text[start:end], "The Model was run again. It then reached  High accuracy")

    def test_curly_quote_marks_beside_an_ellipsis_are_not_text_to_find(self):
        text = "He said \u201cno\u201d. Then recall improved in mice and it fell in older rats. A \u201clast\u201d note."
        start, end = locate("\u201crecall improved in mice\u201d ... \u201cfell in older rats\u201d", text)
        self.assertEqual(text[start:end], "recall improved in mice and it fell in older rats")

    def test_damaged_records_are_named_not_shown_as_empty(self):
        folder = self.run_folder()
        (folder / "claims.json").write_text('[{"claim_id": "C1"', encoding="utf-8")
        text = _Page(render(folder)).text
        self.assertIn("could not be read: claims.json", text)
        self.assertNotIn("No claims were saved", text)

    def test_command_never_shows_a_traceback_for_damaged_records(self):
        for number, (name, value) in enumerate((
                ("sources.json", [{"source_id": "S1", "title": "T", "content": "a \ud800 b"}]),
                ("sources.json", [None]), ("audit.json", {"results": [3]}), ("harness.json", {"components": []}),
                ("evidence.json", [{"evidence_id": ["x"]}]), ("claims.json", [{"claim_id": "C1"}]))):
            with self.subTest(name=name, value=value):
                folder = self.run_folder(files={name: value})
                with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
                    main(["RUN-1", "--root", str(self.root)])
                self.assertNotIn("Traceback", err.getvalue())
                folder.rename(self.root / f"done-{number}")

    def test_a_path_the_console_cannot_print_still_gives_a_page(self):
        folder = self.run_folder()
        target = self.root / "p\u0142\u4e2d.html"
        raw = io.BytesIO()
        with contextlib.redirect_stdout(io.TextIOWrapper(raw, encoding="cp1252")) as out:
            self.assertEqual(main([str(folder), "--root", str(self.root), "--out", str(target)]), 0)
            out.flush()
        self.assertTrue(target.is_file())
        self.assertIn(b"Proof page:", raw.getvalue())

    def test_out_never_attaches_a_hidden_stream_to_a_record(self):
        folder = self.run_folder()   # on Windows "audit.json:x.html" writes inside audit.json's file
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["RUN-1", "--root", str(self.root), "--out", str(folder / "audit.json:x.html")]), 1)
        self.assertIn("Not written", err.getvalue())

    def test_out_never_replaces_a_run_record_or_another_file(self):
        folder = self.run_folder()
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        other = self.root / "notes.html"
        other.write_text("my notes")
        link = self.root / "alias.html"
        targets = [folder / "audit.json", folder / "new.json", other]
        try:
            link.symlink_to(folder / "sources.json")
            targets.append(link)
        except OSError:   # Windows without the symlink right
            pass
        for target in targets:
            with self.subTest(target.name), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["RUN-1", "--root", str(self.root), "--out", str(target)]), 1)
                self.assertIn("Not written", err.getvalue())
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)
        self.assertEqual(other.read_text(), "my notes")
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):   # its own earlier page may be replaced
                self.assertEqual(main(["RUN-1", "--root", str(self.root), "--out", str(self.root / "p.html")]), 0)

    def test_newest_run_uses_the_saved_time_when_two_start_in_one_second(self):
        for name, created in (("RUN-20261223T000000Z-ffffffff", "2026-12-23T00:00:00.100000Z"),
                              ("RUN-20261223T000000Z-00000000", "2026-12-23T00:00:00.900000Z")):
            (self.root / "runs" / name).mkdir(parents=True)
            (self.root / "runs" / name / "task.json").write_text(
                json.dumps({"question": "Q", "created_at": created}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--root", str(self.root)]), 0)
        self.assertIn("00000000", out.getvalue())

    def test_command_gives_one_clear_line_when_there_is_no_run(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["--root", str(self.root)]), 1)
            self.assertEqual(main(["RUN-nope", "--root", str(self.root)]), 1)
        self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
