#!/bin/sh
# usage: compare_bins.sh OLD_BIN NEW_BIN DIR_OF_PPM WORKDIR
# Encodes every PPM with both binaries and decodes every .lrn with both, compares bytes.
set -e
old=$1 new=$2 src=$3 w=$4
mkdir -p "$w"
n=0 bad=0
for f in "$src"/*.ppm; do
  b=$(basename "$f" .ppm)
  "$old" c "$f" "$w/$b.old.lrn"; "$new" c "$f" "$w/$b.new.lrn"
  cmp -s "$w/$b.old.lrn" "$w/$b.new.lrn" || { echo "ENC DIFF $b"; bad=$((bad+1)); }
  for t in 1 3; do
    "$old" d "$w/$b.old.lrn" "$w/$b.old.ppm" -t $t; "$new" d "$w/$b.old.lrn" "$w/$b.new.ppm" -t $t
    cmp -s "$w/$b.old.ppm" "$w/$b.new.ppm" || { echo "DEC DIFF $b t=$t"; bad=$((bad+1)); }
    cmp -s "$f" "$w/$b.new.ppm" || { echo "ROUNDTRIP DIFF $b t=$t"; bad=$((bad+1)); }
  done
  n=$((n+1))
done
echo "$n files, $bad differences"
