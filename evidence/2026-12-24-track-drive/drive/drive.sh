#!/bin/bash
# drive.sh NAME UNTIL [options of track_test.py]: one drive on the track with its recording; everything goes to ~/track-24/NAME
# A name that holds a recording already is refused before anything moves.
here=$(cd "$(dirname "$0")" && pwd); source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
E=~/autorace_ws/src/autorace-team/evidence; export PYTHONPATH=$here:$E/2026-12-24-floor-drive:$E/2026-12-24-bench:$PYTHONPATH PYTHONUNBUFFERED=1
D=~/track-24/$1; [ -e $D/odom.csv ] && { echo "В папке $D уже есть запись, задайте другое имя. Робот не ехал."; exit 1; }
mkdir -p $D
# The memory card is too slow for two recordings with pictures. race.sh leaves bag.txt when the MCAP recording runs, and
# bag_pictures.py takes the pictures out of it after the drive.
[ -e $D/bag.txt ] && hz=0 || hz=8
python3 $here/track_record.py $D ${HZ:-$hz} 900 > $D/record.log 2>&1 & r=$!
python3 $here/track_test.py "${@:2}" --out $D/drive.npz > $D/say.log 2>&1; code=$?; touch $D/stop; wait $r; cat $D/status.txt >> $D/record.log; exit $code
