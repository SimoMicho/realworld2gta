#!/bin/bash
# usage: GTA=<game folder> console.sh [seconds] < commands     (see console.cpp for the commands)
D="${GTA:-$HOME/mnt/Grand Theft Auto V}/rw2gta_dev"; id=$(date +%s%N)
{ echo "$id"; cat; } > "$D/next.txt"; cat "$D/next.txt" > "$D/in.txt"
for i in $(seq $(( ${1:-40} * 2 ))); do grep -q "done $id" "$D/out.txt" 2>/dev/null && break; sleep .5; done
cat "$D/out.txt"
