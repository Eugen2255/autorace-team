# AutoRace 2026 · Шлагбаум и финиш

Со стартовой позы секции `x=0`, `y=-0,905 м`, курс `π`, робот обнаружил стоп-линию, остановился перед ней, дождался визуального подтверждения подъёма стрелы и проехал левый разворот. Для отдельного опыта финишным створом принято считать дальний край клетчатой линии старта и финиша в модели. Полный круг проверяется отдельным заездом. [Ревизия симулятора `ddc04d7`](https://github.com/virusapex/my_robot/tree/ddc04d7049fca631177eab6b711205d96c85f9f3)

| Измерение | Результат |
|---|---:|
| Зазор от переднего угла габарита до стоп-линии | 5,32 см |
| Неподвижное ожидание с закрытой стрелой | 2,16 с |
| Команды движения за время подтверждённого ожидания | 0 |
| Первая команда движения после того, как камера увидела подъём | через 0,389 с |
| Зазор от заднего края габарита до пройденного створа | 11,06 см |
| Минимальный запас до продольной ленты | 6,0 см |
| Измеренные позы с касанием ленты | 0 из 1 051 |

Границы линий взяты из STL и проверены по позам Gazebo. Охват всей машины проверен прямоугольником 30 × 23 см с учётом её курса, колёс и задних углов. После завершения робот сохранял нулевую скорость в измеренном интервале 1,08 с.

Камера оценивает расстояние до поперечной белой линии по проекции на дорогу. Для разрешения проезда нужны подтверждённая стоп-линия, наблюдение опущенной стрелы и три свежих кадра, на которых видна поднятая красная метка. Дальше контроллер охраняет траекторию по лидару и ведёт машину по колёсной одометрии с курсом из IMU.

## Как повторить

Из `~/autorace_ws` после сборки запустите режим. В обоих терминалах подключите одни и те же ROS и overlay.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch autorace_lane gate_finish.launch.py rviz:=false \
  gz_args:="-s -r --headless-rendering autorace_2026.sdf"
```

Когда `robocar` создан, подключите измеритель позы и запустите опыт. Скрипт опускает стрелу, выставляет робота в начале секции, ждёт остановки, поднимает стрелу и записывает данные. Для повтора используйте новый запуск контроллера и новый каталог.

```bash
model_id=$(gz model -m robocar -p | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
pose_plugin='plugins: {name: "gz::sim::systems::PosePublisher" filename: "gz-sim-pose-publisher-system" innerxml: "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>"}'
gz service -s /world/autorace_2026/entity/system/add \
  --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean --timeout 6500 \
  --req "entity: {id: $model_id,type: MODEL} $pose_plugin"

cd ~/autorace_ws/src/autorace-team
out=evidence/2026-12-03-gate-finish
python3 "$out/run_gate_finish.py" /tmp/gate-finish-trial --bag
python3 "$out/score_gate_finish.py" \
  ../my_robot/robot_bringup/worlds/autorace_2026/meshes /tmp/gate-finish-trial/run.json
```

- [Траектория и скорость](trajectory.png), [кадры камеры](camera.png)
- [Исходные наблюдения](run.json), [метрики](metrics.json), [параметры](../../autorace_lane/config/gate_finish_2026.yaml)
- [ROS bag](gate-bag/0_gate-bag_2026_12_03-14_08_08.mcap) и [метаданные](gate-bag/metadata.yaml)
