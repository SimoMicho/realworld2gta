#!/bin/bash
# usage: cam.sh x y z pitch heading    points a scripted camera at noon in clear weather; the player stays put. See console.sh.
here="$(dirname "$0")"
bash "$here/console.sh" 25 <<C >/dev/null
n BB7454BAFF08FE25 f$1 f$2 f$3 f0 f0 f0
n 5E3CF89C6BCCA67D i26379945 i1
n AE306F2A904BF86E r f5000
C
C=$(grep '^3 ' "${GTA:-$HOME/mnt/Grand Theft Auto V}/rw2gta_dev/out.txt" | cut -d' ' -f2); C=$((16#$C))
bash "$here/console.sh" 25 <<C
n 4D41783FB745E42E i$C f$1 f$2 f$3
n 85973643155D0B07 i$C f$4 f0 f$5 i2
n B13C14F66A00D047 i$C f60
n AE306F2A904BF86E i$C f5000
n 026FB97D0A425F84 i$C i1
n 07E5B515DB0636FC i1 i0 i0 i1 i0 i0
n 47C3B5848C3E45D8 i12 i0 i0
n ED712CA327900C8A s${WEATHER:-EXTRASUNNY}
n A6294919E56FF02A i0
wait 7000
C
