#!/bin/bash
# SUBMIT WITH: SC_ROOT=learned-ik-<x> JOB_ENV="LEARNED_IK_ROOT=\$HOME/learned-ik-<x>" \
#     bash cluster/submit_job.sh cluster/inventory_tree_job.sh -s 8 -q xeon-p8
# READ-ONLY inventory of a project tree before it is deleted (Tommy 2026-12-21: delete
# ~/learned-ik-mb "if it can be deleted without losing anything"). A job, not the login node:
# it stats and hashes every file, thousands of Lustre metadata operations.
#
# Writes $ROOT/inventory/listing.tsv: one line per entry outside repo/ (the staged code, which
# is git) -- type (f/d/l), size, mtime, sha256 (regular files; '-' otherwise), path relative to
# $ROOT. Symlinks are listed, never followed. Sentinel $ROOT/inventory/DONE ("OK" or "FAIL ...").
# Nothing outside $ROOT/inventory/ is created, changed or deleted.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:?set LEARNED_IK_ROOT to the tree to inventory}"
source "$ROOT/repo/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$ROOT/repo"   # code integrity (README)
OUT="$ROOT/inventory"; mkdir -p "$OUT"; rm -f "$OUT/DONE"
exec > >(tee "$OUT/job.log") 2>&1
echo "===== inventory of $ROOT on $(hostname) at $(date -Is) ====="
cd "$ROOT" || { echo "FAIL no $ROOT" > "$OUT/DONE"; exit 1; }

find . -mindepth 1 \( -path ./repo -o -path ./inventory \) -prune -o -printf '%y\t%s\t%T@\t%P\n' \
    | sort -t$'\t' -k4 > "$OUT/entries.tsv" || { echo "FAIL find" > "$OUT/DONE"; exit 1; }
awk -F'\t' '$1 == "f" {print $4}' "$OUT/entries.tsv" | tr '\n' '\0' \
    | xargs -0 -r -P 8 -n 64 sha256sum > "$OUT/sha256.txt" || { echo "FAIL sha256sum" > "$OUT/DONE"; exit 1; }
awk -F'\t' 'NR == FNR { h = substr($0, 1, 64); p = substr($0, 67); sha[p] = h; next }
            { print $1 "\t" $2 "\t" $3 "\t" (($4 in sha) ? sha[$4] : "-") "\t" $4 }' \
    "$OUT/sha256.txt" "$OUT/entries.tsv" > "$OUT/listing.tsv"
nf=$(awk -F'\t' '$1 == "f"' "$OUT/listing.tsv" | wc -l); nh=$(wc -l < "$OUT/sha256.txt")
[ "$nf" -eq "$nh" ] || { echo "FAIL hashed $nh of $nf files" > "$OUT/DONE"; exit 1; }
echo "$(wc -l < "$OUT/listing.tsv") entries, $nf files hashed, $(awk -F'\t' '$1 == "f" {s += $2} END {printf "%.2f GB", s / 1e9}' "$OUT/listing.tsv")"
echo "OK" > "$OUT/DONE"
echo "===== done at $(date -Is) ====="
