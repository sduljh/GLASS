import logging

import pandas as pd


logger = logging.getLogger(__name__)


def label_merge(feature_info_df, predictions_df, return_stats=False):
    """Map node predictions back to BAM query names by stable read_id2 values.

    Test-time graph construction may omit nodes that cannot participate in
    message passing. Those nodes have no prediction and are conservatively
    retained in the output BAM rather than treated as negative predictions.
    """
    feature_columns = {"read_id", "read_id2"}
    prediction_columns = {"read_id2", "Predicted_Label"}
    missing_feature = feature_columns - set(feature_info_df.columns)
    missing_prediction = prediction_columns - set(predictions_df.columns)
    if missing_feature or missing_prediction:
        raise ValueError(
            "Missing columns for prediction mapping: "
            f"feature={sorted(missing_feature)}, prediction={sorted(missing_prediction)}"
        )

    feature_map = feature_info_df[["read_id", "read_id2"]].drop_duplicates()
    prediction_map = predictions_df[["read_id2", "Predicted_Label"]].drop_duplicates()

    conflicting_features = feature_map.groupby("read_id2")["read_id"].nunique()
    conflicting_features = conflicting_features[conflicting_features > 1]
    if not conflicting_features.empty:
        raise ValueError(
            f"{len(conflicting_features)} read_id2 values map to multiple BAM query names."
        )

    conflicting_predictions = prediction_map.groupby("read_id2")["Predicted_Label"].nunique()
    conflicting_predictions = conflicting_predictions[conflicting_predictions > 1]
    if not conflicting_predictions.empty:
        raise ValueError(
            f"{len(conflicting_predictions)} read_id2 values have conflicting predictions."
        )

    feature_map = feature_map.drop_duplicates(subset=["read_id2"])
    prediction_map = prediction_map.drop_duplicates(subset=["read_id2"])
    merged_df = prediction_map.merge(
        feature_map,
        on="read_id2",
        how="inner",
        validate="one_to_one",
    )

    feature_ids = set(feature_map["read_id2"])
    prediction_ids = set(prediction_map["read_id2"])
    missing_predictions = feature_ids - prediction_ids
    unknown_predictions = prediction_ids - feature_ids
    logger.info(
        "Prediction mapping: feature_nodes=%d, predicted_nodes=%d, matched_nodes=%d, "
        "nodes_without_prediction=%d, predictions_without_feature=%d",
        len(feature_ids),
        len(prediction_ids),
        len(merged_df),
        len(missing_predictions),
        len(unknown_predictions),
    )
    if merged_df.empty and not feature_map.empty:
        raise ValueError("No predictions could be mapped to BAM records by read_id2.")

    feature_count = len(feature_ids)
    mapping_stats = {
        "feature_nodes": feature_count,
        "predicted_nodes": len(prediction_ids),
        "matched_nodes": len(merged_df),
        "nodes_without_prediction": len(missing_predictions),
        "predictions_without_feature": len(unknown_predictions),
        "prediction_coverage_pct": (
            100.0 if feature_count == 0 else 100.0 * len(merged_df) / feature_count
        ),
    }

    if return_stats:
        return merged_df, mapping_stats
    return merged_df


def filter_bam_by_label(bam_file, output_bam_file, merged_df):
    import pysam

    read_ids_to_remove = set(
        merged_df.loc[merged_df["Predicted_Label"] == 0.0, "read_id"]
    )

    with pysam.AlignmentFile(bam_file, "rb") as bam_in, pysam.AlignmentFile(
        output_bam_file, "wb", header=bam_in.header
    ) as bam_out:
        for read in bam_in:
            if read.query_name not in read_ids_to_remove:
                bam_out.write(read)


def clean(feature_info_df, predictions_df, alignment_bam_path, alignment_bam_filter_path):
    merged_df, mapping_stats = label_merge(
        feature_info_df,
        predictions_df,
        return_stats=True,
    )
    pd.DataFrame([mapping_stats]).to_csv(
        f"{alignment_bam_filter_path}.prediction_mapping.tsv",
        sep="\t",
        index=False,
    )
    filter_bam_by_label(
        alignment_bam_path,
        alignment_bam_filter_path,
        merged_df,
    )
