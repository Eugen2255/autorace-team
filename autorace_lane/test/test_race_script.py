"""The first word of race.sh: a wrong one must not start a drive."""

from pathlib import Path
import re
import subprocess
import sys

import pytest

from autorace_lane.parking import Parking, ParkingConfig


REPO = Path(__file__).resolve().parents[2]
TRACK_DRIVE = REPO / "evidence" / "2026-12-24-track-drive"
STAGES = TRACK_DRIVE / "drive" / "stages.py"


def from_stages(name):
    names = {}
    exec(compile(STAGES.read_text(), STAGES, "exec"), names)
    return names[name]


def ways():
    return from_stages("WAYS")


def ways_on_the_real_track():
    """The stages of the real lap in their order, each with the way driven when it began."""
    log = (TRACK_DRIVE / "data" / "run-20261224-173843.log").read_text()
    lap = log.split("=== Attempt 1 begins")[1].split("=== Attempt 1 ended")[0]
    return {stage: float(way) for stage, way in re.findall(
        r"stage +(\S+) +\| ([\d.]+) m driven", lap)}


@pytest.mark.parametrize("word", [
    "start/stoped", "finish", "Finished", "start/", "/", "gate/open", "--now", "4",
])
def test_wrong_word_starts_nothing_and_names_the_stages(word, tmp_path):
    run = subprocess.run(["bash", REPO / "race.sh", word], capture_output=True, text=True,
                         timeout=20, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert run.returncode == 1
    assert run.stdout == ""
    assert f"«{word}», заезд не начат" in run.stderr
    assert set(ways()) <= set(run.stderr.split())
    assert not list(tmp_path.iterdir())


def test_every_listed_stage_is_accepted():
    for stage in ways():
        assert subprocess.run([sys.executable, STAGES, stage]).returncode == 0


def test_longest_ways_are_those_of_the_real_lap_and_a_quarter_more():
    driven = ways_on_the_real_track()
    assert list(ways()) == [stage for stage in driven if stage in ways()]
    for stage, longest in ways().items():
        assert 1.2 * driven[stage] < longest < 1.25 * driven[stage] + 1, stage
    assert driven["finished"] > 20


def test_drive_ends_at_its_stage_or_at_the_next_one_if_that_is_left_out():
    """With an occupied cell a drive to the parking went on to the barrier."""
    is_over, lap = from_stages("is_over"), list(ways_on_the_real_track())
    for until in ways():
        assert next(stage for stage in lap if is_over(until, stage)) == until
    parking = Parking(ParkingConfig())
    parking.stage = "entering"
    parking.leave_cell()
    assert is_over("parking/parked", "parking/" + parking.stage)


def test_only_the_barrier_is_another_place_to_begin(tmp_path):
    run = subprocess.run(["bash", REPO / "race.sh"], capture_output=True, text=True, timeout=20,
                         env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "FROM": "parking"})
    assert run.returncode == 1
    assert "FROM=gate" in run.stdout
    assert not list(tmp_path.iterdir())
