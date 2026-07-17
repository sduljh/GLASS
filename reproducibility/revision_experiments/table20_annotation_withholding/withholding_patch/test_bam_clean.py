import importlib.util
from pathlib import Path

import pandas as pd
import pytest


MODULE_PATH = Path(__file__).with_name("bam_clean.py")
SPEC = importlib.util.spec_from_file_location("bam_clean_withhold", MODULE_PATH)
bam_clean = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bam_clean)


def test_label_merge_allows_prediction_subset_and_maps_by_read_id2():
    features = pd.DataFrame(
        {
            "read_id": ["read-a", "read-b", "read-c"],
            "read_id2": [20, 10, 30],
        }
    )
    predictions = pd.DataFrame(
        {
            "read_id2": [30, 10],
            "Predicted_Label": [0, 1],
        }
    )

    merged, mapping_stats = bam_clean.label_merge(
        features,
        predictions,
        return_stats=True,
    )

    assert merged.to_dict("records") == [
        {"read_id2": 30, "Predicted_Label": 0, "read_id": "read-c"},
        {"read_id2": 10, "Predicted_Label": 1, "read_id": "read-b"},
    ]
    assert mapping_stats == {
        "feature_nodes": 3,
        "predicted_nodes": 2,
        "matched_nodes": 2,
        "nodes_without_prediction": 1,
        "predictions_without_feature": 0,
        "prediction_coverage_pct": pytest.approx(66.6666666667),
    }


def test_label_merge_rejects_conflicting_prediction_labels():
    features = pd.DataFrame({"read_id": ["read-a"], "read_id2": [10]})
    predictions = pd.DataFrame(
        {"read_id2": [10, 10], "Predicted_Label": [0, 1]}
    )

    with pytest.raises(ValueError, match="conflicting predictions"):
        bam_clean.label_merge(features, predictions)


def test_label_merge_rejects_unknown_schema():
    features = pd.DataFrame({"read_id": ["read-a"], "read_id2": [10]})
    predictions = pd.DataFrame({"read_id2": [10], "label": [0]})

    with pytest.raises(ValueError, match="Missing columns"):
        bam_clean.label_merge(features, predictions)
