#!/usr/bin/env bash
# Retrieve only public metadata. Run selection.py before downloading any strain.
set -euo pipefail
source o4a_sweep/env.sh
cd "$W/metadata"
get_metadata() {
    if [[ -s "$1" ]]; then return; fi
    curl -q -4 -fsSL --proto '=https' --retry 4 --retry-all-errors --retry-delay 2 --connect-timeout 40 \
         --max-time 180 -o "$1.part" "https://gwosc.org/$2"
    mv "$1.part" "$1"
}
get_metadata catalog.json eventapi/json/GWTC-4.0/
get_metadata strain-md5.txt archive/md5/O4a_4KHZ_R1/strain-hdf.txt
for flag in DATA CBC_CAT1 CBC_CAT2 NO_CBC_HW_INJ NO_BURST_HW_INJ; do
    for detector in H1 L1; do
        name="${detector}_$flag"
        get_metadata "$name.json" "timeline/segments/json/O4a_4KHZ_R1/$name/1368975618/20480400/"
    done
done
