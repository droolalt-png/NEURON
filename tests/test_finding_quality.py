import unittest

from neuron_workbench.finding_quality import goal_statement, quality_flags


class FindingQualityTests(unittest.TestCase):
    def test_pitches_goals_and_vague_statements_are_flagged(self):
        cases = {
            "The Perfect Blend advances the state-of-the-art in aligning LLMs.": ["SELF_PROMOTION"],
            "The proposed technique outperforms existing methods in detecting drift": ["SELF_PROMOTION"],
            "DiffTF++ addresses the challenge of generating diverse 3D assets.": ["GOAL_NOT_RESULT"],
            "This paper presents a framework for agent memory.": ["GOAL_NOT_RESULT"],
            "The theories have been applied to various practical problems.": ["VAGUE"],
        }
        for statement, flags in cases.items():
            self.assertEqual(quality_flags(statement), flags, statement)

    def test_reported_results_are_not_flagged(self):
        for statement in ("On ImageNet, method X reached 81.2% top-1, 1.4 points above baseline Y.",
                          "The method outperforms baselines by 3.1 F1 points on CoNLL.",
                          "Retraining every two weeks recovered most accuracy lost to concept drift.",
                          "In 312 patients, drug Z did not reduce 30-day mortality."):
            self.assertEqual(quality_flags(statement), [], statement)

    def test_a_number_does_not_excuse_a_goal(self):
        self.assertEqual(quality_flags("We propose 3 new benchmarks."), ["GOAL_NOT_RESULT"])

    def test_goal_statements_from_the_2026_10_12_live_run_fail_before_checking(self):
        goals = (
            "The paper investigates how prompt injection attacks can exploit both direct user inputs and "
            "inter-agent communication to leak sensitive information and trigger cross-agent infections.",
            "This paper investigates jailbreak strategies against various state-of-the-art LLMs.",
            "The chapter introduces the basic concepts of concept drift in AI systems.",
            "GraphRAG addresses traditional RAG limitations through three key innovations.",
            "A novel hybrid algorithm with random disturbance is proposed to prevent the premature "
            "convergence of Particle Swarm Optimization (PSO).",
        )
        for statement in goals:
            self.assertTrue(goal_statement(statement), statement)
        results = (
            "Quantization techniques can offer up to 40% faster inference compared to full-precision versions.",
            "Preference as Reward (PAR) is effective for actor-critic RL algorithms, especially when value "
            "estimates become unstable, and works across different base models.",
            "OmniSync outperforms prior methods in visual quality and lip sync accuracy.",
            "The study examines 312 patients and finds drug Z did not reduce 30-day mortality.",
        )
        for statement in results:   # results, or a number the verifier should weigh
            self.assertFalse(goal_statement(statement), statement)


if __name__ == "__main__":
    unittest.main()
