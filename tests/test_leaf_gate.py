"""Tests for the tomato-leaf check and its decision boundary."""

import unittest

import numpy as np
from PIL import Image

from agrodetect.leaf_gate import LeafAnalyzer, LeafGate
from agrodetect.train_gate import select_threshold


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


class FakeModel:
    def __init__(self, feature, probabilities):
        self.feature = feature
        self.probabilities = probabilities

    def __call__(self, batch, training=False):
        return Tensor([[self.feature]]), Tensor([self.probabilities])


class LeafGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = LeafGate(
            mean=np.array([0.0]),
            scale=np.array([1.0]),
            coefficients=np.array([1.0]),
            intercept=0.0,
            threshold=0.7,
        )
        self.image = Image.new("RGB", (20, 20))
        self.classes = ["Tomato___Early_blight", "Tomato___healthy"]

    def test_rejects_even_when_condition_confidence_is_high(self):
        analyzer = LeafAnalyzer(FakeModel(-4.0, [0.99, 0.01]), self.classes, self.gate)
        self.assertIsNone(analyzer.analyze(self.image))

    def test_accepts_and_ranks_conditions_after_leaf_check(self):
        analyzer = LeafAnalyzer(FakeModel(4.0, [0.15, 0.85]), self.classes, self.gate)
        predictions = analyzer.analyze(self.image)
        self.assertIsNotNone(predictions)
        self.assertEqual(predictions[0].label, "Tomato___healthy")
        self.assertAlmostEqual(predictions[0].confidence, 0.85)

    def test_threshold_respects_false_accept_limit_with_ties(self):
        negatives = np.array([0.1, 0.2, 0.5, 0.5, 0.9])
        threshold = select_threshold(negatives, 0.2)
        self.assertLessEqual(int(np.sum(negatives >= threshold)), 1)

    def test_threshold_requires_validation_negatives(self):
        with self.assertRaises(ValueError):
            select_threshold(np.array([]), 0.03)


if __name__ == "__main__":
    unittest.main()
