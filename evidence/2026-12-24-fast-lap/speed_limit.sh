#!/bin/bash
# speed_limit.sh [M/S]: how fast robocar_runtime on this robot lets it drive. Without a number it only shows the limit.
# speed_limit.sh 0.30 raises it, speed_limit.sh 0.10 puts it back. The turn limit stays. Restart the runtime afterwards.
set -eu
file=${RUNTIME_CORE:-~/robocar_runtime_ws/src/robocar_runtime/robocar_runtime/core.py}
line='targets = \(max\(-([0-9.]+), min\(([0-9.]+), v\)\), max\(-0\.3, min\(0\.3, w\)\)\)'
[ "$(grep -cE "$line" "$file")" = 1 ] || { echo "the line with the limits is not the expected one, nothing changed:"; grep -n "targets" "$file"; exit 1; }
if [ $# = 1 ]; then
  [[ $1 =~ ^0\.(10|15|20|25|30)$ ]] || { echo "0.10, 0.15, 0.20, 0.25 or 0.30"; exit 1; }
  [ -f "$file.original" ] || cp -p "$file" "$file.original"
  sed -i -E "s/$line/targets = (max(-$1, min($1, v)), max(-0.3, min(0.3, w)))/" "$file"
  python3 -m py_compile "$file"
fi
grep -nE "$line" "$file"
