# Input: "paste -d' ' base.txt f.txt". Counts differing lines by threads/width/depth/block and by function.
$1 ~ /^t/ {
    n = NF / 2; d = 0
    for (i = 1; i <= n; i++) if ($i != $(i + n)) d = 1
    if (!d) next
    if ($2 == "gftt") { c[$1 " gftt " $3 " " $4]++; next }
    c[$1 " " $2 " " $8 " " $6]++
    for (f = 0; f < 3; f++) if ($(9 + f) != $(9 + f + n)) fn[f]++
}
END {
    for (k in c) printf "  differs: %s x%d\n", k, c[k]
    printf "  per function (minEig, harris, eigVecs): %d, %d, %d\n", fn[0], fn[1], fn[2]
}
