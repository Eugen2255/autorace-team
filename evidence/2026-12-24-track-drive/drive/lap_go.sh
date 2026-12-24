#!/bin/bash
# lap_go.sh NAME UNTIL [options]: puts the robot on the start with spoken help, then drives. The person at Safety and the green light start it.
here=$(cd "$(dirname "$0")" && pwd); source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash; cd $here
[ -e ~/track-24/$1/odom.csv ] && { echo "В папке ~/track-24/$1 уже есть запись, задайте другое имя. Робот не ехал."; exit 1; }
mkdir -p ~/track-24/$1; : > ~/track-24/$1/say.log
PYTHONUNBUFFERED=1 python3 stand.py 30 > ~/track-24/$1/stand.log 2>&1 || exit 1
bash drive.sh "$1" "$2" --go "${@:3}"
