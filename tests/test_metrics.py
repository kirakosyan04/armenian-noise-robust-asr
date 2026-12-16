import unittest

from evaluation.summarize import summarize


class TestMetrics(unittest.TestCase):

    def test_corpus_aggregation(self):
        rows = [
            {
                "level": "clean",
                "reference": "a",
                "baseline": "x",
                "improved": "a",
            },
            {
                "level": "medium",
                "reference": "b c d",
                "baseline": "b c x",
                "improved": "b c d",
            },
        ]

        result = next(iter(summarize(rows)))

        self.assertAlmostEqual(result["Fast WER"], 50.0)
        self.assertAlmostEqual(result["Fast CER"], 50.0)
        self.assertAlmostEqual(result["Our WER"], 0.0)
        self.assertAlmostEqual(result["Our CER"], 0.0)

    def test_cer_excludes_spaces(self):
        rows = [
            {
                "level": "clean",
                "reference": "a b",
                "baseline": "ab",
                "improved": "a b",
            }
        ]

        result = next(iter(summarize(rows)))

        self.assertAlmostEqual(result["Fast CER"], 0.0)
        self.assertGreater(result["Fast WER"], 0.0)


if __name__ == "__main__":
    unittest.main()
