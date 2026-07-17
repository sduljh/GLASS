#!/usr/bin/env python3
"""Run the existing trained GLASS model on one BAM without modifying GLASS code."""

import argparse
import logging
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glass-code-dir", required=True)
    parser.add_argument("--bam", required=True)
    parser.add_argument("--ref-gtf", required=True)
    parser.add_argument("--out-bam", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    code_dir = Path(args.glass_code_dir).resolve()
    sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

    from anno_process import process_junction
    from align_compute import train_preprocess
    from graph_construction import train_consgraph
    from model import BipartiteGCN, data_train, test_model
    from bam_clean import clean
    import __main__
    import torch

    __main__.BipartiteGCN = BipartiteGCN
    globals()["BipartiteGCN"] = BipartiteGCN

    logging.info("GLASS code: %s", code_dir)
    logging.info("Input BAM: %s", args.bam)
    logging.info("Reference GTF: %s", args.ref_gtf)
    junction_df = process_junction(args.ref_gtf)
    feature_df, intron_df = train_preprocess(args.bam, junction_df)
    graph = train_consgraph(feature_df, intron_df)
    device = torch.device(args.device)
    models, weights = data_train(
        train_junction_gtf_file=None,
        train_bam_files=None,
        val_bam_file=None,
        val_junction_gtf_file=None,
        train_device=device,
    )
    predictions_df = test_model(models, weights, graph, device)

    output = Path(args.out_bam)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(output) + ".tmp.bam"
    clean(feature_df, predictions_df, args.bam, temporary)
    os.replace(temporary, output)
    logging.info("Completed: %s", output)


if __name__ == "__main__":
    main()
