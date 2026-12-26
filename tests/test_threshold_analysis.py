import unittest

from src.threshold_analysis import recommend_threshold, threshold_metrics


class ThresholdAnalysisTests(unittest.TestCase):
    def test_metrics_use_inclusive_distance_cutoff(self):
        metrics = threshold_metrics(
            distances=[0.2, 0.4, 0.400001, 0.8],
            labels=[1, 1, 0, 0],
            threshold=0.4,
        )

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["far"], 0.0)
        self.assertEqual(metrics["frr"], 0.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)

    def test_recommendation_prioritizes_balanced_accuracy_then_far(self):
        rows = [
            {"threshold": 0.3, "balanced_accuracy": 0.8, "far": 0.2},
            {"threshold": 0.4, "balanced_accuracy": 0.8, "far": 0.1},
            {"threshold": 0.5, "balanced_accuracy": 0.7, "far": 0.05},
        ]

        self.assertIs(recommend_threshold(rows), rows[1])


if __name__ == "__main__":
    unittest.main()
