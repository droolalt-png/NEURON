"""Bug hunt: a source-cache write cut off part-way (window closed, disk full) left a truncated
<hash>.json behind, and every later read of the same paper failed on it with a JSON error, so
the interrupted paper, re-read next session, failed for good."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neuron_workbench.orchestrator import ORCHESTRATOR_CAPABILITIES
from neuron_workbench.storage import cache as cache_module
from neuron_workbench.storage.cache import SourceCache


class CacheWriteTests(unittest.TestCase):
    def test_write_cut_off_part_way_does_not_poison_the_next_read(self):
        real_dump = json.dump

        def cut_off(payload, handle, **kwargs):
            handle.write(json.dumps(payload, **kwargs)[:40])
            raise OSError("No space left on device")

        with tempfile.TemporaryDirectory() as temporary:
            cache = SourceCache(Path(temporary), ORCHESTRATOR_CAPABILITIES)
            with patch.object(cache_module.json, "dump", cut_off):
                with self.assertRaises(OSError):
                    cache.put("paper text " * 100, {"url": "https://example.test"})
            self.assertIs(cache_module.json.dump, real_dump)
            # was json.JSONDecodeError: Unterminated string ... on every later put of this paper
            digest, hit = cache.put("paper text " * 100, {"url": "https://example.test"})
            self.assertFalse(hit)
            self.assertEqual(json.loads((Path(temporary) / f"{digest}.json").read_text("utf-8"))["content"],
                             "paper text " * 100)
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()), [f"{digest}.json"])


if __name__ == "__main__":
    unittest.main()
