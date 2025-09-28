"""
Unit tests for Multiclass Bayesian Classifier
"""

import pytest
from src.bayesian_classifier import bayesian_classifier

def test_multiclass_case():
    price = [0, 0, 1, 1, 2, 2]
    bedrooms = [[2, 3], [3, 4], [5, 6]]
    parking = [[1, 2], [2, 3], [3, 4]]
    collected_data = [bedrooms, parking]
    given_data = [3, 2]
    result = bayesian_classifier(price, collected_data, given_data)
    assert len(result) == 3
