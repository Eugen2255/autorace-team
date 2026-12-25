"""Plain words for race.sh: report.py sensors REPORT.json tells about check_robocar_sensors, report.py result FOLDER about a drive."""
import json, re, sys
from pathlib import Path
import yaml
LIMIT = 240  # s for an attempt
SENSORS = {"/camera/image_raw": "камера", "/scan": "лидар", "/odom": "одометрия"}
FAULTS = (("invalid", "негодных"), ("stale", "опоздавших"), ("future", "со временем из будущего"), ("out_of_order", "не по порядку"))
COMMANDS = {
    "no_receiver": "команды движения некому выполнять, runtime не запущен",
    "several_receivers": "команды движения выполняет не одна программа, а несколько: {receivers}. Закройте все и начните снова: pkill -INT -f lib/robocar_runtime/runtime",
    "several_publishers": "команды движения шлёт не одна программа, а несколько: {senders}",
    "unknown_publisher": "команды движения шлёт чужая программа: {senders}",
    "wrong_type": "команды движения не того типа: {senders}",
}
RECORDED = (("камера", "/camera/image_raw/compressed"), ("лидар", "/scan"), ("команды", "/cmd_vel"))


def seconds(milliseconds):
    return f"{milliseconds / 1000:.2f}".replace(".", ",")


def sensors(path):
    try:
        text = Path(path).read_text()
        report = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]  # ros2 run adds a line of its own when the check fails
    except ValueError:
        return ["Проверка датчиков не ответила, причина в " + path.replace(".json", ".err")]
    lines = []
    for topic, s in report["sensors"].items():
        faults = [f"{word} {s[key]}" for key, word in FAULTS if s[key]] if s["messages"] else ["сообщений нет"]
        if s["messages"] and not s["pass"] and "blind_ahead_deg" in s:
            faults.append(f"пробел впереди {s['blind_ahead_deg']:.0f}°, сзади {s['blind_behind_deg']:.0f}°")
        if s["messages"]:  # the controller stops the robot when its newest data get older than the limit
            faults.append(f"наибольший возраст данных {seconds(s['oldest_ms'])} с при пределе {seconds(s['age_limit_ms'])} с")
        lines.append(f"{'есть' if s['pass'] else 'ПЛОХО'}: {SENSORS.get(topic, topic)}, {s['rate_hz']:.0f} раз в секунду" + "".join(", " + f for f in faults))
    if not report["lidar_tf"]["pass"]:
        lines.append("ПЛОХО: неизвестно, как лидар стоит на роботе (нет TF)")
    path = report["command_path"]
    names = {"receivers": ", ".join(path["twist_stamped_subscribers"]), "senders": ", ".join(path["publishers"])}
    return lines + ["ПЛОХО: " + COMMANDS[problem].format(**names) for problem in path["problems"]]


def result(folder):
    folder = Path(folder)
    log = (folder / "say.log").read_text()
    stages = [(float(t), name) for t, name in re.findall(r"^ *([\d.]+) s +[-\d.]+ m +stage: (\S+)", log, re.M)]
    # A trial with FROM=gate begins at the barrier, without the traffic light.
    start, first = next(((t, name) for t, name in stages if name in ("start/accelerating", "gate/approach")), (None, None))
    since = "после зелёного" if first == "start/accelerating" else "от начала участка"
    last = next((s for s in stages if s[1] == "finished"), stages[-1] if stages else None)
    if start is None:
        lines = ["SAY Робот не ехал."]
    elif last[1] == "finished":
        lines = [f"SAY Финиш через {last[0] - start:.0f} секунд {since}.", f"Это время до полной остановки за линией. Лимит попытки {LIMIT} с."]
    else:
        lines = [f"Последний участок {last[1]}, робот вошёл в него через {last[0] - start:.0f} с {since}."]
    if "ARMED in Hold" in log and not re.search(r"^end: armed=False", log, re.M):
        lines.insert(0, "SAY! Не знаю, выключены ли моторы. Удержите кнопку, пока она не замигает.")
    if (folder / "bag.txt").exists():
        bag = Path((folder / "bag.txt").read_text().strip())
        try:
            info = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
            count = {t["topic_metadata"]["name"]: t["message_count"] for t in info["topics_with_message_count"]}
            lines.append(f"Запись {bag}, {info['duration']['nanoseconds'] / 1e9:.0f} с: " + ", ".join(f"{word} {count.get(topic, 0)}" for word, topic in RECORDED))
            if missing := [word for word, topic in RECORDED if not count.get(topic) and not (word == "команды" and start is None)]:
                lines.append("SAY В записи нет: " + ", ".join(missing))
        except OSError:
            lines += ["SAY Запись не закончена.", f"Починить её: ros2 bag reindex -s mcap {bag}"]
    return lines + [f"Журналы: {folder}"]


if __name__ == "__main__":
    print("\n".join({"sensors": sensors, "result": result}[sys.argv[1]](sys.argv[2])))
