#!/bin/bash
# usage: drive.sh x y z heading [seconds] [m/s]    puts the player into a car that drives around by itself, for finding crashes and
# measuring the frame rate; prints position, speed and frame time every 5 seconds. See console.sh.
here="$(dirname "$0")"
bash "$here/console.sh" 25 <<C >/dev/null
n 31B73D1EA9F01DA2
n 07E5B515DB0636FC i0 i0 i0 i1 i0 i0
n 239528EACDC3E7DE i0 i1
n AA5F02DB48D704B9 i0
n 963D27A58DF860AC i3990165190
n 239A3351AC1DA385 p f$1 f$2 f$3 i0 i0 i0
wait 4000
n AF35D0D2583051B0 i3990165190 f$1 f$2 f$3 f$4 i0 i0 i0
n F75B0D629E1C063D p r i-1
wait 1000
n 9A9112A0FE9A4713 p i0
n 49733E92263139D1 r
n 9A9112A0FE9A4713 p i0
n 480142959D337D00 p r f${6:-22} i786603
C
for i in $(seq $(( ${5:-60} / 5 ))); do
  bash "$here/console.sh" 15 <<C | grep '^[2-5] ' | cut -d' ' -f3-5 | tr '\n' ';'; echo
n 3FEF770D40960D5A p i1
n D5037BA82E12416F p
n 15C40837039FFAF7
n 15C40837039FFAF7
wait 5000
C
done
