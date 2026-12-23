"""Locked tests for card O2 (verifier retry with backoff). Codex must not edit this file."""
import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from neuron_workbench.adapters import AdapterError
from neuron_workbench.config import Limits
from neuron_workbench.orchestrator import Orchestrator

CUT = "Ollama returned an incomplete response (stop reason not reported, 0 output characters)"


class Events:
    def __init__(self):
        self.items = []

    def emit(self, event, **fields):
        self.items.append((event, fields))


def harness(backoff, outcomes, retries=1):
    orch = Orchestrator.__new__(Orchestrator)
    orch.config = SimpleNamespace(limits=Limits(max_verifier_retries=retries, verifier_retry_backoff=backoff))
    orch.verifier = object()
    calls, waits = [], []

    def generate(store, role, adapter, system, user, model):
        calls.append(role)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    orch._generate = generate
    orch.sleep = waits.append
    store = SimpleNamespace(events=Events())
    return orch, store, calls, waits


class LimitsTests(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(Limits().verifier_retry_backoff, [])

    def test_bounds(self):
        Limits(verifier_retry_backoff=[2, 5, 10])
        Limits(verifier_retry_backoff=[0.5, 60])
        for bad in ([0], [-1], [61], [1, 1, 1, 1, 1, 1]):
            with self.assertRaises(ValidationError):
                Limits(verifier_retry_backoff=bad)


class BackoffTests(unittest.TestCase):
    def test_off_keeps_one_immediate_retry(self):
        orch, store, calls, waits = harness([], [AdapterError(CUT), "ok"])
        self.assertEqual(orch._generate_verifier(store, "s", "u", None), "ok")
        self.assertEqual(len(calls), 2)
        self.assertEqual(waits, [])
        self.assertEqual([e for e, _ in store.events.items], ["RETRY"])

    def test_off_second_failure_raises(self):
        orch, store, calls, waits = harness([], [AdapterError(CUT), AdapterError(CUT), "ok"])
        with self.assertRaises(AdapterError):
            orch._generate_verifier(store, "s", "u", None)
        self.assertEqual(len(calls), 2)

    def test_backoff_waits_then_succeeds(self):
        orch, store, calls, waits = harness([2, 5, 10], [AdapterError(CUT), AdapterError(CUT), "ok"])
        self.assertEqual(orch._generate_verifier(store, "s", "u", None), "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [2, 5])
        retries = [f for e, f in store.events.items if e == "RETRY"]
        self.assertEqual([(f["attempt"], f["wait_seconds"]) for f in retries], [(2, 2), (3, 5)])
        self.assertTrue(all(f["role"] == "verifier" for f in retries))

    def test_backoff_exhausted_raises_last_error(self):
        errors = [AdapterError(CUT + f" #{i}") for i in range(4)]
        orch, store, calls, waits = harness([2, 5, 10], errors + ["ok"])
        with self.assertRaises(AdapterError) as caught:
            orch._generate_verifier(store, "s", "u", None)
        self.assertIn("#3", str(caught.exception))
        self.assertEqual(len(calls), 4)
        self.assertEqual(waits, [2, 5, 10])

    def test_non_retryable_error_is_not_retried(self):
        orch, store, calls, waits = harness([2, 5], [AdapterError("connection refused"), "ok"])
        with self.assertRaises(AdapterError):
            orch._generate_verifier(store, "s", "u", None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])

    def test_zero_retries_wins_over_backoff(self):
        orch, store, calls, waits = harness([2, 5], [AdapterError(CUT), "ok"], retries=0)
        with self.assertRaises(AdapterError):
            orch._generate_verifier(store, "s", "u", None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])

    def test_success_first_try_never_sleeps(self):
        orch, store, calls, waits = harness([2, 5], ["ok"])
        self.assertEqual(orch._generate_verifier(store, "s", "u", None), "ok")
        self.assertEqual((len(calls), waits, store.events.items), (1, [], []))

    def test_default_sleep_is_real(self):
        import time
        self.assertIs(Orchestrator.sleep, time.sleep)


if __name__ == "__main__":
    unittest.main()


class RealStoreTests(unittest.TestCase):
    """O2b: O2's first run crashed on every backoff retry because the real event log refused
    wait_seconds on RETRY; the fake store above could not see that."""

    def test_backoff_retry_through_real_run_store(self):
        import json, tempfile
        from pathlib import Path
        from neuron_workbench.capabilities import ORCHESTRATOR_CAPABILITIES
        from neuron_workbench.storage.runs import RunStore
        with tempfile.TemporaryDirectory() as t:
            store = RunStore(Path(t), "run1", ORCHESTRATOR_CAPABILITIES)
            orch, _, calls, waits = harness([2, 5], [AdapterError(CUT), "ok"])
            self.assertEqual(orch._generate_verifier(store, "s", "u", None), "ok")
            events = [json.loads(l) for l in (Path(t) / "run1" / "events.jsonl").read_text().splitlines()]
            retry = [e for e in events if e["event"] == "RETRY"]
            self.assertEqual([(e["role"], e["attempt"], e["wait_seconds"]) for e in retry], [("verifier", 2, 2)])
            self.assertEqual((len(calls), waits), (2, [2]))
