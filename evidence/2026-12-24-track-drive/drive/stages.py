"""Where a drive on the track may end: stages.py STAGE checks the name for race.sh.

The robot stops as soon as the stage begins. With a wrong name it would drive past that place.
"""
import difflib
import sys

# The longest way to each stage in metres: what the robot drove to it on the real track on 24 December 2026, and a quarter
# more. A robot that has driven farther has missed the stage.
WAYS = {
    "start/stopped": 4, "to_bumps": 4, "bumps": 6, "to_roadworks": 11, "roadworks": 11, "to_parking": 14,
    "parking/survey_turn": 17, "parking/entering": 18, "parking/parked": 20, "to_gate": 21,
    "gate/approach": 25, "gate/waiting_gate": 26, "finished": 30,
}


def explain(name):
    """What to tell a person who has given a name that is not in the list."""
    like = difflib.get_close_matches(name, WAYS, 1)
    return (f"Нет участка «{name}», заезд не начат." + (f" Может быть, {like[0]}?" if like else "")
            + "\nПервое слово — где закончить заезд. Робот встаёт, как только начинается этот участок:\n  "
            + "\n  ".join(WAYS) + "\nБез этого слова он едет весь круг.")


if __name__ == "__main__":
    if sys.argv[1] not in WAYS:
        raise SystemExit(explain(sys.argv[1]))
