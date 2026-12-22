# AutoRace 2026 · Первый запуск реального Robocar

**Срез на 22 декабря 2026 года.** На Orange Pi проверены вход по SSH через локальную сеть и NetBird, публикация кадров камеры, сканов STL‑19P и статуса Pixhawk. Командный контроллер на физическом роботе ещё предстоит проверить. [Руководство Robocar](https://ros.lms.ci.nsu.ru/robocar/index.html) · [ПР14 и допуск](https://ros.lms.ci.nsu.ru/practices/pr14)

## Конфигурация и результаты

| Узел | Конфигурация | Наблюдение |
|---|---|---|
| Orange Pi 5 | Orange Pi Ubuntu 22.04 Jammy, `arm64`, microSD, ROS 2 Humble | Загрузка с `/dev/mmcblk1p1`, вход по локальному SSH и по NetBird подтверждён. |
| USB-камера Global Shutter | `v4l2_camera`, `/dev/video0`, `/camera/image_raw` | ROS 2 получал кадры 640 × 480 в `rgb8` около **30 Гц**. Драйвер принимал `YUYV` и преобразовывал его в `rgb8`. |
| Waveshare STL‑19P | `ldlidar_stl_ros2` с профилем `LDLiDAR_LD19`, UART0-M2, `/dev/ttyS0` на 230400 бод | `/scan` работал стабильно на **10 Гц**. В приведённом измерении период составлял 99–101 мс. |
| Pixhawk | Учебная сборка Rover 4.7.2 с DDS, TELEM1 через UART3-M0, `/dev/ttyS3` на 115200 бод, DDS-домен 23 | Agent установил DDS-сеанс. ROS 2 получил `/ap/status` в домене 23. |

Частоты камеры и лидара измерены отдельно на Orange Pi. Совместный запуск камеры, лидара и Pixhawk в домене 23 — следующий тест.

### Измерение частоты лидара

```text
average rate: 10.000
        min: 0.099s max: 0.101s std dev: 0.00023s window: 33
```

### Принятый статус Pixhawk

```yaml
vehicle_type: 1
armed: false
mode: 10
flying: false
failsafe: []
```

При замере Rover был разоружён и находился в `Auto` (`mode: 10`). Перед проверкой привода режим по чек-листу курса нужно сверить с `Hold` (`mode: 4`). [Режимы Rover 4.7.2](https://ardupilot.org/rover/docs/parameters-Rover-stable-V4.7.2.html)

## Что потребовалось исправить

- Первый образ был собран для Orange Pi PC. Робот загрузился после записи образа для **Orange Pi 5**.
- Камера распозналась как USB-устройство UVC. Драйвер выдавал предупреждение о файле калибровки, при этом поток кадров оставался стабильным.
- У установленного лидара модель **STL‑19P**. Драйвер Slamtec для C1 на 460800 бод завершался по тайм-ауту. После выбора профиля `LDLiDAR_LD19` и скорости 230400 бод появились сканы. [STL‑19P и UART](https://www.waveshare.com/wiki/D500_LiDAR_Kit) · [Исходники драйвера](https://github.com/ldrobotSensorTeam/ldlidar_stl_ros2)
- До обновления QGroundControl показал Rover 4.6.2 и TELEM1 в `MAVLink2` на 57600 бод. Сохранили локальную резервную копию из 935 параметров и обновили Pixhawk учебным образом для Pixhawk1. После прошивки прочитали параметры через MAVLink на Orange Pi. `DDS_ENABLE` уже был равен 1, а порт и домен потребовали настройки.
- Через MAVLink выставили `DDS_DOMAIN_ID=23`, `SERIAL1_PROTOCOL=45` и `SERIAL1_BAUD=115`. После перезагрузки Pixhawk с одним экземпляром Agent появились `establish_session` и `/ap/status`. [Параметры DDS для Robocar](https://ros.lms.ci.nsu.ru/robocar/index.html)
- При параллельном запуске нескольких Agent порт `/dev/ttyS3` оказался открыт одновременно несколькими процессами. Для проверки используйте один Agent, а топики читайте из отдельного SSH-сеанса.
- В одном из запросов `ros2 topic list` завершился ошибкой XML-RPC `!rclpy.ok()`. В том же терминале `ros2 topic echo` прочитал сообщение Pixhawk. Для следующей проверки списка предусмотрен `--no-daemon`.

## Команды для совместной проверки в домене 23

Команды выполняются на Orange Pi в отдельных SSH-сеансах с разоружённым приводом. Подготовленные рабочие области находятся в `~/robocar_sensors_ws` и `~/robocar_dds_ws`. Остановите старые экземпляры датчиков через Ctrl+C в их терминалах, прежде чем запускать их в домене 23.

### Камера

```bash
source /opt/ros/humble/setup.bash
unset ROS_LOCALHOST_ONLY
export ROS_DOMAIN_ID=23
ros2 run v4l2_camera v4l2_camera_node --ros-args \
  -p video_device:=/dev/video0 -r image_raw:=/camera/image_raw
```

### Лидар STL‑19P

```bash
source /opt/ros/humble/setup.bash
source ~/robocar_sensors_ws/install/setup.bash
unset ROS_LOCALHOST_ONLY
export ROS_DOMAIN_ID=23
ros2 run ldlidar_stl_ros2 ldlidar_stl_ros2_node --ros-args \
  -p product_name:=LDLiDAR_LD19 \
  -p port_name:=/dev/ttyS0 \
  -p port_baudrate:=230400 \
  -p topic_name:=scan \
  -p frame_id:=laser_frame
```

### Pixhawk

```bash
source ~/robocar_dds_ws/install/setup.bash
unset ROS_LOCALHOST_ONLY
export ROS_DOMAIN_ID=23
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyS3 -b 115200 -v 4
```

Оставьте драйверы и Agent запущенными. В сеансе проверки выведите типы трёх топиков и проверьте поступление данных.

```bash
source ~/robocar_dds_ws/install/setup.bash
unset ROS_LOCALHOST_ONLY
export ROS_DOMAIN_ID=23
ros2 daemon stop
ros2 topic list -t --no-daemon \
  | grep -E '^(/camera/image_raw|/scan|/ap/status)[[:space:]]'

timeout 8s ros2 topic hz /camera/image_raw
timeout 8s ros2 topic hz /scan
timeout 12s ros2 topic echo /ap/status ardupilot_msgs/msg/Status \
  --once --qos-reliability best_effort
```

## Осталось проверить

- [ ] Увидеть одновременно `/camera/image_raw`, `/scan` и `/ap/status` в домене 23 и сохранить вывод с частотами.
- [ ] Проверить изоляцию командного ROS-домена, калибровку камеры и направление `laser_frame` на физическом роботе.
- [ ] Поднять и проверить одометрию `/odom` и связанное дерево TF.
- [ ] Проверить аппаратный Safety и останов при потере связи или устаревании кадра, затем записать проезд короткого участка.
- [ ] Сверить конфигурацию для сдачи со стеком курса Ubuntu 26.04 и ROS 2 Lyrical. Замеры этого отчёта сняты на Jammy и Humble.
