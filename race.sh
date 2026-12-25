#!/bin/bash
# One whole attempt on the real robot: starts its programs, checks the sensors, starts the controller and the recording,
# helps to put the robot on the start, drives, ends the recording and tells the result.
#
#   bash race.sh                  the full lap, and the same again for the second attempt
#   bash race.sh start/stopped    only until this stage begins, here the first straight and the stop after it
#   bash race.sh watch            only shows the prompts of a drive that is under way
#
# On a Mac it connects to the robot, runs itself there and reads the prompts aloud. The address comes from
# autorace_ws/robot.conf, an ssh config with the hosts robot and robot-far, or from ROBOT=orangepi@ADDRESS before the command.
# Ctrl+C stops the robot and switches the motors off. A lost connection does not: the drive goes on in tmux on the robot,
# which also ends the recording.
# Before the command: NAME=straight names the folder in ~/track-24, PLACE=no gives no help at the start, RECORD=no records nothing,
# FROM=gate drives only the last section: the robot is put before the barrier and goes 5 s after Safety, without the traffic light.
repo=$(cd "$(dirname "$0")" && pwd); E=$repo/evidence; drive=$E/2026-12-24-track-drive/drive
# With a wrong name the robot would drive past the place where it has to stop, so nothing is started.
case ${1:-finished} in watch|inside) ;; *) python3 "$drive/stages.py" "${1:-finished}" || exit 1;; esac

case $FROM in ""|gate) ;; *) echo "Начать можно только со старта или с FROM=gate, от шлагбаума."; exit 1;; esac

if [ "$(uname)" = Darwin ]; then
  if [ "$ROBOT" ]; then to=($ROBOT); else
    conf=$repo/../../robot.conf; [ -e "$conf" ] || { echo "Задайте адрес робота: ROBOT=orangepi@АДРЕС bash race.sh"; exit 1; }
    for h in robot robot-far; do ssh -F "$conf" $h true 2>/dev/null </dev/null && { to=(-F "$conf" $h); break; }; done
    [ "${to[0]}" ] || { echo "Робот не отвечает. Проверьте, что он включён, а Mac в той же сети или с включённым NetBird."; exit 1; }
  fi
  what=$*; lost=
  while :; do
    ssh -t "${to[@]}" "NAME='$NAME' PLACE='$PLACE' RECORD='$RECORD' FROM='$FROM' bash ~/autorace_ws/src/autorace-team/race.sh $what" | python3 -u "$E/2026-12-24-floor-drive/speak.py" -
    [ "${PIPESTATUS[0]}" = 255 ] || break
    echo "Связь с роботом потеряна. Если он ехал, он едет дальше сам: останавливайте его кнопкой Safety. Подключаюсь снова."
    [ "$lost" ] || say -v Milena "Связь потеряна. Останавливайте робота кнопкой."; lost=1; what=watch; sleep 2
  done
  exit
fi

if [ "$1" = inside ]; then  # in the tmux window "drive", which does not need the connection
  trap : INT  # Ctrl+C is for the program that drives; the recording has to be ended after it
  N=$2; shift 2; D=~/track-24/$N
  if [ "$FROM" ]; then bash $drive/drive.sh $N "$1" --go --now --metres 6 "${@:2}"
  elif [ "$PLACE" = no ]; then bash $drive/drive.sh $N "$1" --go "${@:2}"; else bash $drive/lap_go.sh $N "$@"; fi
  bash $drive/lap_window.sh stop; cp ~/track-24/lap.log "$D"; python3 $drive/report.py result "$D" > "$D/result.txt" 2>&1
  exit
fi

source ~/robocar_env.sh >/dev/null 2>&1; source ~/autorace_ws/install/setup.bash
runs(){ [ "$(tmux list-panes -t "robocar:$1" -F '#{pane_dead}' 2>/dev/null)" = 0 ]; }  # the program in this tmux window
fail(){ trap '' INT; echo "SAY! $1"; [ $# = 1 ] || printf '%s\n' "${@:2}"; bash $drive/lap_window.sh stop; exit 1; }
ask(){ echo "SAY $1"; echo "Enter — продолжить, Ctrl+C — остановиться."; read -r || fail "Заезд не начат."; }

if runs drive; then
  echo "Заезд уже идёт, показываю его подсказки."; D=$(readlink -f ~/track-24/last); from=-3
elif [ "$1" = watch ]; then
  cat ~/track-24/last/result.txt 2>/dev/null || echo "Заезд не начат, запустите race.sh ещё раз."; exit
else
  [ $# = 0 ] && set -- finished; from=+1
  N=${NAME:-lap-$(date +%H%M%S)}; D=~/track-24/$N; [ -e "$D" ] && { echo "Папка $D уже есть, задайте другое имя: NAME=..."; exit 1; }
  mkdir -p "$D"; touch "$D/stand.log" "$D/say.log"; ln -sfn "$D" ~/track-24/last
  trap 'echo; fail "Остановлено. Робот не ехал."' INT

  echo "=== 1 из 4. Agent, камера, лидар и runtime"
  bash $drive/lap_window.sh stop  # left from the last attempt; the sensors are checked without the controller
  for try in 1 2 3; do
    bash $E/2026-12-24-floor-drive/start/start_all.sh 2>&1 | tee "$D/start.log"
    pgrep -f "lib/robocar_runtime/runtime " >/dev/null && break
    grep -q "armed: true" "$D/start.log" && fail "Моторы уже включены." "Удержите Safety, пока кнопка не замигает, и выключите моторы:" \
      "  source ~/robocar_env.sh; ros2 service call /ap/arm_motors ardupilot_msgs/srv/ArmMotors '{arm: false}'"
    [ $try = 3 ] && fail "Робот не готов." "Pixhawk не отвечает, или runtime не запустился. Что случилось, написано выше."
    grep -q "armed: false" "$D/start.log" && { echo "Перевожу Pixhawk в Hold."; ros2 service call /ap/mode_switch ardupilot_msgs/srv/ModeSwitch "{mode: 4}" >/dev/null; }
  done
  tmux has-session -t robocar 2>/dev/null || tmux new-session -d -s robocar -n shell -x 200 -y 50  # all was started by hand elsewhere
  limit=$(bash $E/2026-12-24-fast-lap/speed_limit.sh 2>/dev/null | sed -nE 's/.*min\(([0-9.]+), v\).*/\1/p')
  [ -z "$limit" ] || echo "Предел скорости runtime: $limit м/с"
  case $limit in 0.1|0.10|0.15) echo "SAY Предел скорости не поднят. За двести сорок секунд круг не проехать.";; esac

  echo "=== 2 из 4. Датчики"
  for try in 1 2 3; do
    timeout 60 ros2 run autorace_lane check_robocar_sensors --seconds 5 --odom-heading > "$D/sensors.json" 2> "$D/sensors.err" && good=1 && break
    # the runtime remembers how the clocks differ; if the clock of the robot was set after its start, its odometry is late
    [ $try = 2 ] && tmux respawn-pane -k -t robocar:runtime 2>/dev/null && echo "Датчики не в порядке, перезапускаю runtime." && sleep 7
  done
  python3 $drive/report.py sensors "$D/sensors.json"; [ "$good" ] || ask "Датчики не прошли проверку."
  left=$(df -m --output=avail ~ | tail -1); [ $left -gt 3000 ] || ask "Мало места на диске, осталось $((left)) мегабайт."

  echo "=== 3 из 4. Контроллер и запись"
  if [ "$RECORD" != no ]; then
    record=record:=true
    ros2 topic info --no-daemon --spin-time 3 /camera/image_raw/compressed 2>/dev/null | grep -q "Publisher count: [1-9]" || fail "Камера не даёт кадров для записи." \
      "Поставьте пакеты, перезапустите камеру и повторите:" "  sudo apt install ros-humble-compressed-image-transport ros-humble-rosbag2-storage-mcap" \
      "  tmux kill-window -t robocar:camera" "Ехать без записи: RECORD=no перед командой."
  fi
  : > ~/track-24/lap.log; bash $drive/lap_window.sh $record \
    ${FROM:+--launch-prefix $drive/from_$FROM.py --launch-prefix-filter autorace_lap}
  for i in $(seq 80); do sleep .5; grep -q "start/waiting_green" ~/track-24/lap.log && ready=1 && break; done
  [ "$ready" ] || { tail -20 ~/track-24/lap.log; fail "Контроллер не запустился." "Что случилось, написано выше."; }
  if [ "$record" ]; then
    for i in $(seq 60); do
      sleep .5; bag=$(ls -dt ~/autorace_bags/run-*/ 2>/dev/null | head -1)
      [ "$bag" -nt "$D/start.log" ] && [ "$(du -sk "$bag" | cut -f1)" -gt 300 ] && echo "$bag" > "$D/bag.txt" && break
    done
    [ -e "$D/bag.txt" ] || { grep -i "bag\|record" ~/track-24/lap.log | tail -8; fail "Запись не идёт." "Причина выше. Чаще всего не стоит пакет:" \
      "  sudo apt install ros-humble-rosbag2-storage-mcap" "Ехать без записи: RECORD=no перед командой."; }
    echo "Запись идёт: $bag"
  fi

  on=$(cut -d. -f1 /proc/uptime)
  [ $on -gt 180 ] || { echo "SAY Робот недавно включён. Не трогайте его ещё $((180 - on)) секунд."; echo "Enter — не ждать."; read -r -t $((180 - on)); }
  [ -z "$FROM" ] || ask "Поставьте робота посередине полосы, носом к шлагбауму. До стоп-линии примерно сорок сантиметров. Стрелу опустите."
  tmux new-window -d -t robocar -n drive "PLACE=$PLACE FROM=$FROM bash $repo/race.sh inside $N $*" || fail "Заезд не запустился."
fi

echo "=== 4 из 4. Заезд. Ctrl+C останавливает робота. Журналы: $D"
trap 'echo "Останавливаю робота."; tmux send-keys -t robocar:drive C-c' INT
tail -q -n $from -F "$D/stand.log" "$D/say.log" 2>/dev/null & t=$!
while runs drive; do sleep .5; done; sleep 1; kill $t
cat "$D/result.txt"
