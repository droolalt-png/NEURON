"""R29: entity_gate fails a claim with no verifier call, so a name the source spells a little
differently must not count as unseen: a plural ("LLMs" for "LLM"), or a hyphen or space
variant ("Llama-3" for "Llama 3"). A different name must still be caught."""
import unittest

from neuron_workbench.finding_quality import unseen_entities

SOURCE = "We compare large language models (LLM) such as GPT-4 and Llama 3 on GSM8K and MMLU-Pro."


class EntityVariantTests(unittest.TestCase):
    def test_plural_of_a_seen_name_passes(self):
        self.assertEqual(unseen_entities("LLMs improve.", [SOURCE]), [])
        self.assertEqual(unseen_entities("LLMs' accuracy improves.", [SOURCE]), [])
        self.assertEqual(unseen_entities("The LLMs beat GPT-4s on GSM8K.", [SOURCE]), [])

    def test_hyphen_or_space_variant_passes(self):
        self.assertEqual(unseen_entities("Llama-3 improves.", [SOURCE]), [])
        self.assertEqual(unseen_entities("Llama3 improves.", [SOURCE]), [])
        self.assertEqual(unseen_entities("MMLU Pro scores rise.", [SOURCE]), [])   # "MMLU" alone is seen anyway
        self.assertEqual(unseen_entities("GPT4 beats Llama 3.", [SOURCE]), [])

    def test_variant_in_the_source_side_passes(self):
        self.assertEqual(unseen_entities("LLM accuracy improves.", ["Results for several LLMs."]), [])
        self.assertEqual(unseen_entities("Llama 3 improves on GSM-8K.", ["Llama-3 on GSM8K"]), [])

    def test_a_different_name_is_still_unseen(self):
        self.assertEqual(unseen_entities("GPT-5 beats Llama-4.", [SOURCE]), ["GPT-5", "Llama-4"])
        self.assertEqual(unseen_entities("LLMs beat SVAMPs.", [SOURCE]), ["SVAMPs"])
        self.assertEqual(unseen_entities("GPT-40 improves.", [SOURCE]), ["GPT-40"])   # not "GPT-4" + a trailing 0


if __name__ == "__main__":
    unittest.main()
