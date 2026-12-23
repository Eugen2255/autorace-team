# AutoRace 2026 · Первый запуск реального Robocar

**Проверки 22–23 декабря 2026 года.** На Orange Pi проверены вход по SSH через локальную сеть и NetBird, публикация кадров камеры, сканов STL‑19P, статуса Pixhawk и одометрии. Командный контроллер на физическом роботе ещё предстоит проверить. [Руководство Robocar](https://ros.lms.ci.nsu.ru/robocar/index.html) · [ПР14 и допуск](https://ros.lms.ci.nsu.ru/practices/pr14)

## Конфигурация и результаты

| Узел | Конфигурация | Наблюдение |
|---|---|---|
| Orange Pi 5 | Orange Pi Ubuntu 22.04 Jammy, `arm64`, microSD, ROS 2 Humble | Загрузка с `/dev/mmcblk1p1`, вход по локальному SSH и по NetBird подтверждён. |
| USB-камера Global Shutter | `v4l2_camera`, `/dev/video0`, `/camera/image_raw` | ROS 2 получал кадры 640 × 480 в `rgb8` около **30 Гц**. Драйвер принимал `YUYV` и преобразовывал его в `rgb8`. |
| Waveshare STL‑19P | `ldlidar_stl_ros2` с профилем `LDLiDAR_LD19`, UART0-M2, `/dev/ttyS0` на 230400 бод | `/scan` работал стабильно на **10 Гц**. В приведённом измерении период составлял 99–101 мс. |
| Pixhawk | Учебная сборка Rover 4.7.2 с DDS, TELEM1 через UART3-M0, `/dev/ttyS3` на 115200 бод, DDS-домен 23 | Agent установил DDS-сеанс. ROS 2 получил `/ap/status` в домене 23. |

В таблице выше и замерах ниже приведены результаты отдельных запусков 22 декабря.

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
- В одном из запросов `ros2 topic list` завершился ошибкой XML-RPC `!rclpy.ok()`. В том же терминале `ros2 topic echo` прочитал сообщение Pixhawk. На совместной проверке 23 декабря список получили с `--no-daemon`.

## Совместная проверка в домене 23 · 23 декабря

Камера, лидар и micro-ROS Agent работали одновременно на Orange Pi. Все три топика появились в списке ROS 2, затем по каждому из них получили данные.

| Топик | Тип | Результат |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Средние по окнам `ros2 topic hz` — 30,239, 23,424, 20,442 и 22,737 Гц. Максимальная пауза между полученными кадрами — 300 мс. Камера запустилась в 640 × 480 и публиковала `rgb8`. |
| `/scan` | `sensor_msgs/msg/LaserScan` | В последнем выведенном окне из 63 сообщений — 9,842 Гц, интервалы 99–201 мс. Драйвер публиковал в кадре `laser_frame` против часовой стрелки, без обрезки углов. |
| `/ap/status` | `ardupilot_msgs/msg/Status` | Получен статус Rover с `armed: false`, `mode: 4` (Hold), `external_control: true` и `failsafe: []`. |

При старте драйверов и в командах ROS 2 CLI появлялось сообщение `sequence size exceeds remaining buffer`. Чтение трёх топиков продолжилось. Источник сообщения и его связь с паузами между кадрами ещё предстоит выяснить. Предупреждение об отсутствующем файле калибровки камеры также сохранилось.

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

## Одометрия и TF · 23 декабря

На Orange Pi запущен `robocar_runtime` из `~/robocar_runtime_ws` на Humble в домене 23. Запуск `bringup.launch.py` с `ap_estimator_verified:=true` поднял `robot_state_publisher` и runtime. Runtime сообщил, что управление выключено и стартовые команды отсутствуют.

- Сообщение `/odom` получено с `frame_id: odom` и `child_frame_id: base_footprint`. На неподвижном роботе `linear.x` был около −0,0014 м/с. В шести выведенных окнах частота составляла 9,75–9,83 Гц, интервалы между сообщениями — 82–125 мс.
- `tf2_echo odom base_footprint` сначала ждал кадр, затем напечатал четыре преобразования с последовательными метками времени. Наличие динамического TF подтверждено.
- `robot_state_publisher` загрузил сегмент `laser_frame`. Вывод запросов `base_link → laser_frame` и `odom → laser_frame` пока не сохранён.
- Сообщение `sequence size exceeds remaining buffer` повторилось при запуске нод и в ROS 2 CLI. Одометрия и динамический TF при этом поступали.

## Ревью кода и порядок исправлений

Проверяли [коммит 043b885](https://github.com/Eugen2255/autorace-team/tree/043b885). Пакет собрался в контейнере ROS 2 Lyrical, все 146 штатных тестов прошли. Сценарии с командами и датчиками воспроизвели отдельно на тестовых кадрах, синтетических сообщениях и имитации сервисов. Поведение привода на этих сценариях ещё предстоит проверить на стенде. Совместимость с Humble оценили по исходникам ROS 2.

**Состояние на 23 декабря.** Отмеченные пункты исправлены и покрыты тестами, полный круг в Gazebo после правок пройден. На Humble правки проверены в контейнере, на роботе их ещё не запускали. [Проверка на Humble](../2026-12-23-humble-check/README.md) Второе ревью нашло ещё пять ошибок, они исправлены в тот же день. [Ревью кода 23 декабря](../2026-12-23-code-review/README.md) · [Исправления и замеры](../2026-12-23-spec-completion/README.md)

### 1. Управление приводом

- [ ] **Удерживать остановку по `Hold` после обрыва команд.** Через 251 мс тишины сессия переходит в `idle` и игнорирует следующий `Hold`. При восстановлении потока первая ненулевая команда запрашивает `Guided`. В тесте повторный запрос должен оставаться заблокированным до явной нулевой команды контроллера. [cmd_session.py](../../autorace_lane/autorace_lane/cmd_session.py#L42-L84) **Решение 23 декабря: код не менять.** После 0,3 с тишины `robocar_runtime` сам уходит в `Hold`, и с такой блокировкой короткая заминка оставила бы робота стоять. Заезд останавливают через `enabled false`, Safety или Disarm.
- [x] **Проверять время и значения скоростей до включения управления.** Команда возрастом 9 с и свежая команда с `NaN` по отдельности запустили процедуру включения. Оба случая должны блокировать запросы смены режима, включения управления и передачу движения. [cmd_session.py](../../autorace_lane/autorace_lane/cmd_session.py#L124-L129)
- [x] **Устранить гонку двух попыток включения.** Если старый успешный ответ приходит во время новой попытки, дополнительный ноль может закрыть уже принятую сессию. Проверить оба порядка ответов после остановки и повторного запуска. Состояние клиента должно совпадать с состоянием `robocar_runtime`. [cmd_session.py](../../autorace_lane/autorace_lane/cmd_session.py#L155-L188)

### 2. Камера, лидар и проверка готовности

- [x] **Останавливать разгон при повреждённых кадрах.** После старта кадры `rgb8` размером 640 × 480 с одним байтом данных проходили проверку свежести. Несмотря на ошибку декодирования, команда выросла до 0,24 м/с. При неполном буфере или ошибке декодирования контроллер должен выдать ноль и сбросить скорость разгона. [section_sensors.py](../../autorace_lane/autorace_lane/section_sensors.py#L115-L121) · [lap_node.py](../../autorace_lane/autorace_lane/lap_node.py#L117-L153)
- [ ] **Проверять угловое покрытие скана.** Обзор от −90° до +90° позволил движение задним ходом, а лучи от +16° до +75° дали свободный путь прямо. В обоих тестах движение в непросматриваемую область должно блокироваться. [roadworks.py](../../autorace_lane/autorace_lane/roadworks.py#L86-L104) · [scan_guard.py](../../autorace_lane/autorace_lane/scan_guard.py#L33-L60)
- [x] **Проверять получателя команд в `check_robocar_sensors`.** Сейчас достаточно одного подписчика `TwistStamped`, даже если это только `rosbag2_recorder`. На физическом роботе проверка канала `/cmd_vel` должна выявлять отсутствие штатного получателя при включённой записи. [check_robocar_sensors.py](../../autorace_lane/autorace_lane/check_robocar_sensors.py#L95-L106)

### 3. Полный круг

- [x] **Повторно подтверждать зелёный после блокировки старта.** Пока препятствие удерживало выход на нуле, контроллер накопил скорость. После освобождения пути на красный первая ненулевая команда составила 0,24 м/с. При неподвижном роботе на старте проверить ожидание нового подтверждения зелёного и плавный разгон с нуля. [lap_node.py](../../autorace_lane/autorace_lane/lap_node.py#L131-L153) · [Проверка препятствия](../../autorace_lane/autorace_lane/lap_node.py#L281-L286)
- [x] **Обрабатывать скачок `/odom` при `use_imu_heading:=false`.** Для координат 2,00 → 2,01 → 0 → 0,01 м с шагом 50 мс оценка с IMU закончилась на 2,02 м, без IMU — на 0,01 м. При сбросе источника нужно сохранить пройденный путь либо остановиться до восстановления привязки. [section_sensors.py](../../autorace_lane/autorace_lane/section_sensors.py#L132-L154)

### 4. Сборка и запись под ROS 2 Humble

- [x] **Проверить зависимости на чистой установке.** В манифесте указан `tf2_ros`, Python-модуль поставляет `tf2_ros_py`. Добавить явную зависимость и проверить импорт в `lane_guard`, `autorace_lap` и `check_robocar_sensors`. [package.xml](../../autorace_lane/package.xml#L22) · [Пакет Python для Humble](https://github.com/ros2/geometry2/blob/humble/tf2_ros_py/package.xml) Проверено в чистом контейнере Humble. `rosdep` нужно запускать с `--skip-keys "ament_python robot_bringup"`.
- [x] **Исправить запись при `record:=true`.** Запуск передаёт `--topics`, а Humble принимает имена топиков позиционно. Проверить короткую запись в Humble и Lyrical через `ros2 bag info` и убедиться, что в MCAP есть сообщения ожидаемых топиков. [robocar_real.launch.py](../../autorace_lane/launch/robocar_real.launch.py#L134-L139) · [Парсер Humble](https://github.com/ros2/rosbag2/blob/humble/ros2bag/ros2bag/verb/record.py) · [Парсер Lyrical](https://github.com/ros2/rosbag2/blob/lyrical/ros2bag/ros2bag/verb/record.py) Запись проверена на обеих версиях.

### 5. Стенд и полигон

- [ ] **Согласовать профиль камеры с реальным потоком.** В конфигурации заданы 896 × 672 и геометрия симулятора. На Orange Pi проверен поток 640 × 480. Для выбранного режима сверить фактический размер, измерить положение и наклон камеры, получить `fx / ширина` из калибровки и проверить распознавание на кадрах с полигона. [robocar_real.yaml](../../autorace_lane/config/robocar_real.yaml) Размер в конфигурации заменён на 640 × 480, калибровка и кадры остались.

## Осталось проверить

- [x] Увидеть одновременно `/camera/image_raw`, `/scan` и `/ap/status` в домене 23 и сохранить результаты замеров.
- [ ] Повторить замер пауз между кадрами и локализовать сообщение `sequence size exceeds remaining buffer`. Сравнить вывод ROS 2 CLI в том же домене при запущенном и остановленном Agent на разоружённом роботе.
- [ ] Проверить изоляцию командного ROS-домена, калибровку камеры и направление `laser_frame` на физическом роботе.
- [x] Запустить штатный `robocar_runtime`, получить `/odom` и проверить динамический TF `odom → base_footprint` на неподвижном роботе.
- [ ] Проверить `base_link → laser_frame` и `odom → laser_frame`, затем выполнить пассивную проверку командой `ros2 run autorace_lane check_robocar_sensors --seconds 5 --domain 23 --odom-heading`. Контроллер берёт курс из одометрии: ориентация из `/ap/imu/experimental/data` для этого не годится, в [Rover 4.7.2](https://github.com/ArduPilot/ardupilot/blob/Rover-4.7.2/libraries/AP_DDS/AP_DDS_Client.cpp) она записана в осях NED и в другом порядке полей. Поверните робота на 90° и сравните с курсом в `/odom`: в симуляторе ошибка 16° к концу зигзага не дала контроллеру перейти к стройке.
- [ ] Записать `/scan` на полигоне и посмотреть `widest_blind_arc_deg` в `check_robocar_sensors`. Драйвер STL‑19P пишет `NaN` там, где луч не вернулся. При слепой зоне шире 10° контроллер не поедет.
- [ ] Поднять пределы `robocar_runtime`: из архива курса он пропускает только 0,10 м/с и 0,30 рад/с, и круг по расчётной модели занимает около 258 с при лимите 240 с. [Что изменить](../2026-12-23-humble-check/README.md#как-поднять-пределы-на-роботе)
- [ ] Прочитать `CRUISE_SPEED`, `CRUISE_THROTTLE` и `MOT_THR_MAX` на Pixhawk. С пробными значениями курса 0,1 / 35 / 40 потолок скорости около 0,11 м/с, а на старте контроллер просит 0,28 м/с. В симуляторе с таким потолком круг занимает 231 с из 240 с, а бонус за разгон теряется. [Замеры](../2026-12-23-lap-speed/README.md)
- [ ] Сверить рулеткой блоки стройки с симулятором: центры через 49 см вдоль полосы и в 18,8 см от её оси. По ним контроллер исправляет одометрию. Если расстановка другая, поставить `correct_by_blocks: false` и поменять размеры объезда в [roadworks.py](../../autorace_lane/autorace_lane/roadworks.py). В пробном заезде записать `/autorace_lap/correction`: он показывает, на сколько ушла одометрия. [Как работает поправка](../2026-12-23-place-correction/README.md)
- [ ] После каждой попытки сохранить лог `run-<время>.log` и сделать запись в [журнале работы](../../JOURNAL.md). [Как читать лог](../../autorace_lane/README.md#лог-заезда)
- [ ] Пройти список из ревью: частота `/ap/status`, опоздание `/odom`, постановка на старте, маркер парковки, медленный поворот. [Список](../2026-12-23-code-review/README.md#проверить-на-роботе)
- [ ] Проверить аппаратный Safety и останов при потере связи или устаревании кадра, затем записать проезд короткого участка.
- [ ] Сверить конфигурацию для сдачи со стеком курса Ubuntu 26.04 и ROS 2 Lyrical. Замеры этого отчёта сняты на Jammy и Humble.
