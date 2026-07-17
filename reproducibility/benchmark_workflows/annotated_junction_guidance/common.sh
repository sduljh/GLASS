#!/bin/bash

load_assembler_row() {
    local manifest="$1"
    local row_index="$2"
    local line
    line="$(awk -v i="$row_index" 'BEGIN{FS="\t"} NR==i+1 {print; exit}' "$manifest")"
    [[ -n "$line" ]] || { echo "[ERROR] no manifest row for index $row_index" >&2; return 1; }
    IFS=$'\t' read -r SAMPLE SPECIES REF_GTF REF_FA CONDITION BAM SAMPLE_OUTDIR <<< "$line"
    export SAMPLE SPECIES REF_GTF REF_FA CONDITION BAM SAMPLE_OUTDIR
}

ensure_bam_index() {
    local bam="$1"
    local samtools_bin="${SAMTOOLS:-samtools}"
    [[ -s "$bam" ]] || { echo "[ERROR] missing BAM: $bam" >&2; return 1; }
    "$samtools_bin" quickcheck "$bam"
    if [[ ! -s "${bam}.bai" && ! -s "${bam%.bam}.bai" ]]; then
        "$samtools_bin" index -@ 4 "$bam"
    fi
}

run_gffcompare() {
    local ref_gtf="$1"
    local query_gtf="$2"
    local prefix="$3"
    local gffcompare_bin="${GFFCOMPARE:-gffcompare}"
    [[ -s "$ref_gtf" ]] || { echo "[ERROR] missing reference GTF: $ref_gtf" >&2; return 1; }
    [[ -s "$query_gtf" ]] || { echo "[ERROR] missing query GTF: $query_gtf" >&2; return 1; }
    if [[ -s "${prefix}.summary.txt" ]]; then
        echo "[SKIP] existing ${prefix}.summary.txt"
        return 0
    fi
    if [[ -s "$prefix" ]]; then
        cp "$prefix" "${prefix}.summary.txt"
        echo "[RECOVER] existing gffcompare summary: $prefix"
        return 0
    fi
    "$gffcompare_bin" -r "$ref_gtf" -o "$prefix" "$query_gtf" \
        > "${prefix}.stdout" 2> "${prefix}.stderr"
    if [[ -s "$prefix" ]]; then
        cp "$prefix" "${prefix}.summary.txt"
    elif [[ -s "${prefix}.stats" ]]; then
        cp "${prefix}.stats" "${prefix}.summary.txt"
    elif [[ -s "${prefix}.stdout" ]]; then
        cp "${prefix}.stdout" "${prefix}.summary.txt"
    elif grep -qE 'Query mRNAs|Intron chain level|Transcript level' "${prefix}.stderr"; then
        cp "${prefix}.stderr" "${prefix}.summary.txt"
    else
        echo "[ERROR] gffcompare summary missing for $query_gtf" >&2
        return 1
    fi
}
