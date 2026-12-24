#!/bin/bash
# usage: shots.sh '[{"x":0,"y":0,"z":2,"turn":0,"tilt":0.1,"distance":40}, ... four views]' [map number, 0 = first in the list]
# Four pictures of a generated map in one sheet, /tmp/shots/sheet.png. The app must be running on port 8124 (see CLAUDE.md).
mkdir -p /tmp/shots; timeout 170 node "$(dirname "$0")/shots.js" "${2:-0}" "$1" || exit 1
"${PYTHON:-/tmp/venv/bin/python}" - <<'P'
from PIL import Image
im=Image.new('RGB',(2000,1500))
for i in range(4): im.paste(Image.open(f'/tmp/shots/p{i}.png').convert('RGB').crop((340,60,1440,860)).resize((1000,750)),((i%2)*1000,(i//2)*750))
im.save('/tmp/shots/sheet.png')
P
