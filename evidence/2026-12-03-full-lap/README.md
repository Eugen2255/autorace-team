# AutoRace 2026 · Непрерывный круг

Воспроизводимый заезд начинается со штатной позиции Gazebo. Робот дожидается зелёного, останавливается в зоне торможения, проходит обе неровности и зигзаг, объезжает стройку, паркуется передом и возвращается на полосу. Перед шлагбаумом робот ждёт подъёма стрелы. В конце он полностью пересекает клетчатую линию и останавливается.

Судейские воздействия ограничены переключением светофора и стрелы и выбором исходной расстановки. Положение робота в ходе заезда измеряется через Gazebo только для проверочного скрипта. Контроллер использует RGB, лидар, колёсную одометрию и ориентацию IMU. Отдельные переходы проложены для геометрии этого мира. Финишный створ в замерах принят по дальнему краю клетчатой линии модели. [Командный репозиторий](https://github.com/Eugen2255/autorace-team) · [Ревизия симулятора `ddc04d7049fca631177eab6b711205d96c85f9f3`](https://github.com/virusapex/my_robot/tree/ddc04d7049fca631177eab6b711205d96c85f9f3)

## Результаты

Зафиксированная версия контроллера в локальной рабочей копии — `cc967a72afa9729be2dfef6cabb63406ac65d5e6`. На этой версии измерены два заезда со штатного старта.

| Расстановка | Свободная клетка | Время до остановки | До ленты | До препятствий | Габарит за финишем |
|---|---|---:|---:|---:|---:|
| Первый блок и занятая клетка слева | Правая | 245,86 с | 4,4 см | 5,6 см | 10,86 см |
| Первый блок и занятая клетка справа | Левая | 245,91 с | 4,4 см | 5,6 см | 10,77 см |

Среди 12 361 измеренной позы касаний ленты, краёв парковки или препятствий не было. В обоих заездах запас внутри зоны торможения превысил 2,8 см, а внутри выбранной клетки — 14,4 см. Обе неровности пройдены, зафиксированный подъём модели составил 12,6 мм на каждой. Робот стоял перед закрытой стрелой 2,16 с и продолжил движение после распознавания подъёма.

Сборка и 88 тестов пакета прошли. Проверка ROS-графа обнаружила четыре исправных датчиковых потока и одного издателя команд в домене заезда. Параллельная проверка в другом домене этих топиков не увидела. Замеры относятся к симулятору. [Проверка топиков](sensor-topics.json) · [Проверка изолированного домена](isolated-domain.json)

## Схема узлов

```mermaid
flowchart LR
    Sim["Gazebo / robocar"] --> Bridge["ros_gz_bridge"]
    Bridge -->|RGB| Lane["lane_detector"]
    Bridge -->|RGB, scan, odom, IMU, clock| Lap["autorace_lap"]
    Lane -->|центр полосы| Lap
    Lap -->|TwistStamped /cmd_vel| Adapter["cmd_vel_adapter"]
    Adapter -->|Twist /sim/cmd_vel| Bridge
    Bridge --> Sim
    Sim -.->|позы для измерений| Probe["run_lap.py"]
    Lap -.->|команды и фазы для записи| Probe
```

`autorace_lap` — единственный издатель публичного `/cmd_vel`. Движение при запуске выключено. Секция включается явной командой `enabled=true`, которую подаёт проверочный скрипт. При потере свежего кадра, скана или локализации команда обнуляется. На неровностях и зигзаге требуется ещё и достоверная оценка центра полосы.

## Как повторить

Из `~/autorace_ws` соберите пакет и запустите мир с общим контроллером.

```bash
source /opt/ros/lyrical/setup.bash
colcon build --packages-select autorace_lane --symlink-install
source install/setup.bash
ros2 launch autorace_lane autorace_lap.launch.py rviz:=false \
  gz_args:="-s -r --headless-rendering autorace_2026.sdf"
```

После появления `robocar` во втором терминале подключите ROS и overlay, добавьте измеритель фактической позы и запустите сценарий. Для второго варианта запустите мир заново и замените оба `left` на `right`. Каталог записи у каждого запуска должен быть новым.

```bash
model_id=$(gz model -m robocar -p | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
pose_plugin='plugins: {name: "gz::sim::systems::PosePublisher" filename: "gz-sim-pose-publisher-system" innerxml: "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>"}'
gz service -s /world/autorace_2026/entity/system/add \
  --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean --timeout 6500 \
  --req "entity: {id: $model_id,type: MODEL} $pose_plugin"

cd ~/autorace_ws/src/autorace-team
out=evidence/2026-12-03-full-lap
python3 "$out/run_lap.py" /tmp/autorace-lap-left --first left --occupied left --bag
python3 "$out/score_lap.py" \
  ../my_robot/robot_bringup/worlds/autorace_2026/meshes /tmp/autorace-lap-left/run.json
```

Скрипт измерения проверяет порядок фаз, движение только после зелёного, полную остановку в зоне торможения, высоту обеих неровностей, выбор сторон объезда, въезд передом и выезд задним ходом, закрытую паузу перед стрелой и остановку всего габарита за створом. При сравнении с геометрией мира используется прямоугольник 30 × 23 см. Проверка выполняется по каждой измеренной позе с шагом около 0,04 с.

## Записи

- [Две траектории](trajectory.png) и [полные метрики](metrics.json)
- [Позы и состояние при первом блоке слева](first-left.json), [ROS bag](first-left-bag/0_lap-bag_2026_12_03-14_16_36.mcap), [метаданные](first-left-bag/metadata.yaml)
- [Позы и состояние при первом блоке справа](first-right.json), [ROS bag](first-right-bag/0_lap-bag_2026_12_03-14_21_25.mcap), [метаданные](first-right-bag/metadata.yaml)
