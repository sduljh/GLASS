#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("usage: bambu_wrapper.R <bam> <reference.fa> <reference.gtf> <Free|Guided> <output_dir>")
}

suppressPackageStartupMessages(library(bambu))

bam <- args[[1]]
genome <- args[[2]]
reference_gtf <- args[[3]]
mode <- args[[4]]
output_dir <- args[[5]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

annotations <- NULL
if (mode == "Guided") {
  annotations <- prepareAnnotations(reference_gtf)
}

se <- bambu(
  reads = bam,
  annotations = annotations,
  genome = genome,
  discovery = TRUE
)
writeBambuOutput(se, path = output_dir)

