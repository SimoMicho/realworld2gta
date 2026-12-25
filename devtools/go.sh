#!/bin/bash
# usage: go.sh x y z heading    puts the player there and gives the camera back to them. See console.sh.
bash "$(dirname "$0")/console.sh" 25 <<C
n 31B73D1EA9F01DA2
n 07E5B515DB0636FC i0 i0 i0 i1 i0 i0
n 239A3351AC1DA385 p f$1 f$2 f$3 i0 i0 i0
n 8E2530AA8ADA980E p f$4
n B4EC2312F4E5B1F1 f0
wait 3000
n 3FEF770D40960D5A p i1
C
