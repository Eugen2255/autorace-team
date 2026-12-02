# AutoRace 2026 · Старт и торможение

Со штатной позиции `x=-1,42 м`, `y=-1,74 м` робот дождался зелёного, разогнался до 0,24 м/с и остановился всем габаритом внутри зоны торможения. Проверка выполнена в Gazebo на [ревизии симулятора `ddc04d7`](https://github.com/virusapex/my_robot/tree/ddc04d7049fca631177eab6b711205d96c85f9f3).

## Результаты

В двух заездах с итоговыми настройками робот оставался неподвижным на красном и жёлтом и останавливался внутри зоны с запасом не менее 2,36 см. В записанном повторе все 113 команд до зелёного были нулевыми. Первая команда движения пришла через 0,123 с после того, как камера увидела зелёный. Через 12,34 с после зелёного робот получил нулевую команду остановки, а затем почти 2 с простоял с нулевой скоростью по одометрии. Среди 567 измеренных поз касаний продольной ленты не было.

## Как работает режим

Камера различает яркие лампы светофора в верхней части стартового кадра. Движение разрешается после трёх последовательных кадров с зелёным и при свежих данных камеры, одометрии и контроллера полосы. Ускорение ограничено 0,32 м/с², крейсерская скорость — 0,24 м/с.

Детектор проецирует ближний край коричневой зоны на плоскость дороги. По трём согласованным оценкам и синхронизированной колёсной одометрии он задаёт цель для оси робота в 24 см после начала зоны. Скорость перед целью ограничивается по оставшемуся пути с замедлением 0,24 м/с². После остановки команды остаются нулевыми. При потере надёжной зоны есть ограничение пути поиска. Единственным издателем `/cmd_vel` остаётся `lane_guard`, который продолжает проверять полосу и лидар.

## Как повторить

После сборки из `~/autorace_ws` подключите ROS и overlay в каждом терминале.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch autorace_lane robocar_lane.launch.py start_brake:=true rviz:=false \
  gz_args:="-s -r --headless-rendering autorace_2026.sdf"
```

Для ручной демонстрации из второго терминала включите контроллер полосы. Затем запустите цикл светофора. Новый заезд начинается с нового запуска симулятора.

```bash
ros2 param set /lane_controller enabled true
ros2 run referee_console sim_track_control light cycle
```

Для автоматического замера дождитесь создания `robocar`. При свежем запуске вместо ручных команд подключите датчик позы Gazebo и запустите скрипт. Он сам включает контроллер, проводит через красный, жёлтый и зелёный, проверяет переходы и записывает ROS bag. Укажите новый каталог вывода для каждого опыта.

```bash
model_id=$(gz model -m robocar -p | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
pose_plugin='plugins: {name: "gz::sim::systems::PosePublisher" filename: "gz-sim-pose-publisher-system" innerxml: "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>"}'
gz service -s /world/autorace_2026/entity/system/add \
  --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean --timeout 6500 \
  --req "entity: {id: $model_id,type: MODEL} $pose_plugin"

cd ~/autorace_ws/src/autorace-team
report=evidence/2026-12-02-start-brake
python3 "$report/run_start.py" /tmp/start-brake-trial --bag
python3 "$report/score_start.py" \
  ../my_robot/robot_bringup/worlds/autorace_2026/meshes \
  /tmp/start-brake-trial/run.json
```

## Как измеряли

Для проверки использованы позы Gazebo с частотой 25 Гц. Весь габарит аппроксимирован прямоугольником 30 × 23 см с запасом под колёса и углы кузова. Границы зоны взяты из сетки `surface-14.stl`. Позиция Gazebo нужна только скрипту замера. На протяжении заезда проверялся зазор всего прямоугольника до продольной ленты, при остановке измерялся зазор до каждой стороны зоны.

## Материалы

- [График скорости и траектория с габаритом](trajectory.png)
- [Кадры камеры](camera.png)
- [Данные повтора](run.json), [данные первого заезда](first-run.json) и [метрики повтора](metrics.json)
- [ROS bag](start-bag/0_start-bag_2026_12_02-16_40_25.mcap) и [метаданные](start-bag/metadata.yaml)
- [Параметры режима](../../autorace_lane/config/start_brake_2026.yaml)

Сборка пакета и `colcon test --packages-select autorace_lane --python-testing pytest` прошли. Всего 72 теста. Результат относится к штатному старту симулятора AutoRace 2026.
