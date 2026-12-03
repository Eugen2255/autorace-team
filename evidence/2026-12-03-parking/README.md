# AutoRace 2026 · Парковка передом

Робот выбрал свободную клетку, заехал в неё передом, полностью остановился внутри и вернулся на полосу в обоих вариантах расстановки. Стартовая поза `x=-1,72 м`, `y=0,035 м`, направление вдоль полосы на восток. Проверена модель из [ревизии симулятора `ddc04d7`](https://github.com/virusapex/my_robot/tree/ddc04d7049fca631177eab6b711205d96c85f9f3).

| Занятая клетка | Куда заехал робот | Запас стоящего габарита до края клетки | Запас до маркера | Проверенное время без движения |
|---|---|---:|---:|---:|
| Левая | Правая | 14,33 см | 36,4 см | 1,96 с |
| Правая | Левая | 14,62 см | 36,6 см | 1,96 с |

Проверено 2 423 позы с габаритом 30 × 23 см. Во время манёвра габарит не пересекал край дорожного покрытия, продольную ленту, разделитель или препятствие. В обоих опытах робот вернулся вдоль полосы к `x≈-0,246 м` и остановился. Позы Gazebo использовались для измерения результата.

## Как работает режим

На старте машина поворачивает камеру к клеткам, сохраняя положение оси на полосе. Камера ищет зелёный маркер в проекциях клеток, а лидар подтверждает тот же выбор. Для начала манёвра нужны три согласованных наблюдения. У нужной клетки робот разворачивается передом к парковке и въезжает. После стоянки он выезжает задним ходом и возвращается в направление движения.

Контроллер ведёт машину по колёсному перемещению и курсу из IMU. В первом опыте с одной колёсной одометрией фактический поворот был примерно на 9° больше ожидаемого, и кузов оказался слишком близко к разделителю. С поправкой по IMU измеренная ошибка курса на стоянке составила 0,02° в обеих расстановках. В обе стороны движения проверяются свежесть камеры, скана, одометрии и курса, а также попадание препятствий в ближайшую часть траектории всего корпуса.

## Как повторить

Из `~/autorace_ws` после сборки запустите режим парковки.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch autorace_lane parking.launch.py rviz:=false \
  gz_args:="-s -r --headless-rendering autorace_2026.sdf"
```

Во втором терминале подключите те же ROS и overlay. Дождитесь создания `robocar`, подключите датчик позы для замера и передайте скрипту сторону **занятой** клетки. Новый опыт начинайте с нового запуска режима и с новым каталогом вывода.

```bash
model_id=$(gz model -m robocar -p | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
pose_plugin='plugins: {name: "gz::sim::systems::PosePublisher" filename: "gz-sim-pose-publisher-system" innerxml: "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>"}'
gz service -s /world/autorace_2026/entity/system/add \
  --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean --timeout 6500 \
  --req "entity: {id: $model_id,type: MODEL} $pose_plugin"

cd ~/autorace_ws/src/autorace-team
out=evidence/2026-12-03-parking
python3 "$out/run_parking.py" left /tmp/parking-left --bag
python3 "$out/score_parking.py" \
  ../my_robot/robot_bringup/worlds/autorace_2026/meshes \
  /tmp/parking-left/run.json
```

## Материалы

- [Траектории с габаритами](trajectory.png) и [кадры камеры](camera.png)
- [Занята левая](left-occupied.json), [занята правая](right-occupied.json), [метрики](metrics.json)
- [ROS bag с занятой левой клеткой](left-bag/0_parking-bag_2026_12_02-17_18_16.mcap) и [ROS bag с занятой правой клеткой](right-bag/0_parking-bag_2026_12_02-17_19_46.mcap)
- [Параметры парковки](../../autorace_lane/config/parking_2026.yaml)

Команда `colcon test --packages-select autorace_lane --python-testing pytest` подтвердила 84 пройденных теста.
