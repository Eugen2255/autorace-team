# AutoRace 2026 · Объезд стройки

В двух заездах Gazebo робот прошёл все три блока со свободной стороны. Первый блок слева дал последовательность «справа → слева → справа», первый блок справа — «слева → справа → слева». Начальная поза для обеих расстановок `x=0,23 м`, `y=1,72 м`, курс `π` в сторону стройки. Скорость — 0,075 м/с. Проверена модель из [ревизии симулятора `ddc04d7`](https://github.com/virusapex/my_robot/tree/ddc04d7049fca631177eab6b711205d96c85f9f3).

| Первый блок | Позы | Запас до ближайшего блока | Запас до ленты | Время |
|---|---:|---:|---:|---:|
| Слева | 684 | 4,94 см | 4,0 см | 26,64 с |
| Справа | 683 | 5,0 см | 4,0 см | 26,60 с |

Ни одна из измеренных поз не пересекала блоки или продольную ленту. Зазоры проверены по прямоугольнику 30 × 23 см, который включает колёса и задние углы. На выходе робот остановился около `x=-1,59 м`. Для отдельной проверки защиты второй блок перенесли на намеченный путь. Контроллер сообщил `obstacle_in_sweep` и остановился с продольным запасом 7,6 см до передней стороны блока.

## Логика режима

На входе контроллер подтверждает сторону первого блока по трём сканам. Для остальных блоков используется штатное чередование. На одометрии контроллер сопровождает одну из двух зеркальных траекторий, рассчитанных для геометрии этого участка. Камера нужна для контроля свежести кадров. Для защиты лучи лидара преобразуются в систему координат робота, после чего проверяется положение всего габарита вдоль ближайшей части намеченной дуги. Свежая камера, одометрия и достоверный скан обязательны для движения. В запуске секции только `roadworks` публикует `TwistStamped` в `/cmd_vel`.

## Как повторить

После сборки из `~/autorace_ws` подключите ROS и overlay в каждом терминале и запустите отдельный режим секции.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch autorace_lane roadworks.launch.py rviz:=false \
  gz_args:="-s -r --headless-rendering autorace_2026.sdf"
```

Во втором терминале дождитесь создания `robocar`, подключите датчик позы для замера и запустите опыт. Скрипт выставляет заданную расстановку и стартовую позу, включает контроллер и сохраняет наблюдения. Для расстановки с первым блоком справа замените `left` на `right` и укажите новый каталог. Каждый заезд начинайте с нового запуска режима. Для проверки перекрытия пути добавьте `--blocked` к команде скрипта.

```bash
model_id=$(gz model -m robocar -p | sed -n 's/^Model: \[\([0-9]*\)\]/\1/p')
pose_plugin='plugins: {name: "gz::sim::systems::PosePublisher" filename: "gz-sim-pose-publisher-system" innerxml: "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>25</update_frequency>"}'
gz service -s /world/autorace_2026/entity/system/add \
  --reqtype gz.msgs.EntityPlugin_V --reptype gz.msgs.Boolean --timeout 6500 \
  --req "entity: {id: $model_id,type: MODEL} $pose_plugin"

cd ~/autorace_ws/src/autorace-team
out=evidence/2026-12-02-roadworks
python3 "$out/run_roadworks.py" left /tmp/roadworks-left --bag
python3 "$out/score_roadworks.py" \
  ../my_robot/robot_bringup/worlds/autorace_2026/meshes \
  /tmp/roadworks-left/run.json
```

## Материалы

- [Траектории и габариты](trajectory.png) и [кадры камеры](camera.png)
- [Позы при первом блоке слева](left.json), [позы при первом блоке справа](right.json) и [метрики заездов](metrics.json)
- [Замер остановки на перекрытом пути](blocked.json) и [его метрики](blocked-metrics.json)
- [ROS bag для первого блока слева](left-bag/0_roadworks-bag_2026_12_02-16_49_58.mcap) и [ROS bag для первого блока справа](right-bag/0_roadworks-bag_2026_12_02-16_51_08.mcap)
- [Параметры участка](../../autorace_lane/config/roadworks_2026.yaml)

Сборка `autorace_lane` и `colcon test --packages-select autorace_lane --python-testing pytest` прошли. Всего 78 тестов. Отдельный режим рассчитан на стартовую позу и размеры секции в Gazebo.
