import datetime as dt
from pathlib import Path

from langchain.tools import tool

from lift_log import Session, parse_log, personal_records, weekly_volume

LOG_FILE = Path(__file__).parent / "data" / "lifts.log"


def _sessions() -> list[Session]:
    return parse_log(LOG_FILE.read_text())


@tool
def get_personal_record(exercise: str) -> dict:
    """Best set ever for one exercise, by estimated one-rep max."""
    name = exercise.strip().lower()
    pr = personal_records(_sessions()).get(name)
    if pr is None:
        return {"error": f"no lifts logged for {exercise!r}"}
    return {
        "exercise": name,
        "date": pr.date.isoformat(),
        "weight_kg": pr.weight,
        "reps": pr.reps,
        "e1rm_kg": round(pr.e1rm, 1),
    }


@tool
def get_weekly_volume(date: str) -> dict:
    """Total kg lifted per exercise in the week (Mon to Sun) that contains a date, YYYY-MM-DD."""
    year, week, _ = dt.date.fromisoformat(date).isocalendar()
    key = f"{year}-W{week:02d}"
    volume = weekly_volume(_sessions()).get(key, {})
    return {"week": key, "volume_kg": volume, "total_kg": sum(volume.values())}


TOOLS = [get_personal_record, get_weekly_volume]
