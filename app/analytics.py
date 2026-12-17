"""Calculate visitor-flow statistics from stored crossing events."""
from contextlib import closing

from app.database import connect_db


def get_run_analytics(run_id: str, interval_seconds: int = 5):
    if interval_seconds <= 0:
        raise ValueError("Interval must be positive")

    with closing(connect_db()) as conn:
        events = conn.execute("""
            SELECT event_type, video_time_s
            FROM crossing_events
            WHERE run_id = ?
            ORDER BY video_time_s, id
        """, (run_id,)).fetchall()

    entries = 0
    exits = 0
    buckets = {}

    for event in events:
        event_type = event["event_type"]
        if event_type == "ENTRY":
            entries += 1
            key = "entries"
        elif event_type == "EXIT":
            exits += 1
            key = "exits"
        else:
            continue

        start = int(event["video_time_s"] // interval_seconds) * interval_seconds
        bucket = buckets.setdefault(start, {
            "start_s": start,
            "end_s": start + interval_seconds,
            "entries": 0,
            "exits": 0,
            "total_crossings": 0,
        })
        bucket[key] += 1
        bucket["total_crossings"] += 1

    total = entries + exits

    return {
        "run_id": run_id,
        "entries": entries,
        "exits": exits,
        "total_crossings": total,
        "net_flow": entries - exits,
        "distribution": {
            "entries_percent": round(entries / total * 100, 2) if total else 0,
            "exits_percent": round(exits / total * 100, 2) if total else 0,
        },
        "interval_seconds": interval_seconds,
        # Only intervals containing events are included.
        "traffic_over_time": [buckets[start] for start in sorted(buckets)],
    }
