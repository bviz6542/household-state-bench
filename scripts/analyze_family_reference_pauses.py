"""Read saved family episode logs; no simulator, model, video or hash work.

Usage: python scripts/analyze_family_reference_pauses.py NEW_EPISODE --baseline R19_EPISODE --out comparison.json
"""
import argparse
import bisect
from collections import Counter
import json
import math
from pathlib import Path


ORIGINAL_WINDOWS = (
    ("robot_after_first_two_bags", 41.2, 47.096),
    ("human_after_first_entrance_delivery", 93.296, 110.8),
    ("suitcase_waiting_to_work_promotion", 110.096, 111.8),
    ("robot_wait_after_suitcase_promotion", 111.8, 133.8),
)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def actor_of(row):
    if str(row.get("event", "")).startswith("HUMAN_RETURN_TO_WORK_"):
        return "human"
    return row.get("actor") or {0: "robot", 1: "human"}.get(row.get("actor_uid"))


def time_of(row):
    value = row.get("native_time_seconds")
    return float(value) if isinstance(value, (int, float)) else None


def overlaps(rows, start, end):
    return sum(max(0.0, min(r["end_native"], end) - max(r["start_native"], start))
               for r in rows)


def return_to_work_runs(rows):
    """Match recorded standby job ends; interruption is not an arrival claim."""
    runs, current = [], None
    for row in rows:
        event, now = row["event"], row["native_seconds"]
        if event == "HUMAN_RETURN_TO_WORK_STARTED":
            if current is not None:
                current["end_classification"] = "NO_END_BEFORE_NEXT_START"
            current = dict(actor="human", start_native=now, end_native=None,
                           duration_native_seconds=None, recognized_job_end=False,
                           end_classification="OPEN_AT_RECORDED_STOP")
            runs.append(current)
        elif event in ("HUMAN_RETURN_TO_WORK_COMPLETED",
                       "HUMAN_RETURN_TO_WORK_INTERRUPTED_FOR_CURRENT_WORK"):
            if current is None:
                runs.append(dict(actor="human", start_native=None, end_native=now,
                    duration_native_seconds=None, recognized_job_end=False,
                    end_classification="END_WITHOUT_RECORDED_START", end_event=event))
                continue
            current.update(end_native=now, duration_native_seconds=now-current["start_native"],
                recognized_job_end=True, end_event=event,
                end_classification=("COMPLETED" if event.endswith("_COMPLETED")
                                    else "INTERRUPTED_FOR_CURRENT_WORK"))
            if row.get("current_choice") is not None:
                current["current_choice"] = row["current_choice"]
            current = None
    return runs


def summarize_episode(folder):
    folder = folder.resolve()
    frames = [json.loads(line) for line in (folder / "frame_metadata.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(frames) < 2:
        raise ValueError("Need at least two saved metadata frames: " + str(folder))
    native = load(folder / "events.json", [])
    if isinstance(native, dict):
        native = native.get("events", [])
    private = load(folder / "private_actual_sequence.json", {})
    private = private.get("events", []) if isinstance(private, dict) else private
    result = load(folder / "result.json", {})
    manifest = load(folder / "recording_manifest.json", {})
    progress = result.get("private_progress", {})
    times = [float(r["native_time_seconds"]) for r in frames]
    if not all(math.isfinite(t) for t in times) or any(
            b < a - 1e-7 for a, b in zip(times, times[1:])):
        raise ValueError("Nonfinite or backwards saved native clock: " + str(folder))

    starts = {"robot": [], "human": []}
    milestones = []
    for source, rows in (("native", native), ("private", private)):
        for row in rows:
            event, now, actor = row.get("event"), time_of(row), actor_of(row)
            if now is None:
                continue
            if source == "native" and event == "HUMAN_RETURN_TO_WORK_STARTED":
                starts["human"].append(now)
            if source == "native" and event == "actor_transport_started" and actor:
                starts[actor].append(now)
            if source == "private" and event == "transport_claimed" and actor:
                starts[actor].append(now)
            if source == "private" and event in ("pack_claimed", "human_work_started"):
                starts["human"].append(now)
            if event in ("transport_claimed", "transport_release_acknowledged",
                         "pack_claimed", "human_work_started", "semantic_pack_committed",
                         "bag_mark_ready_committed", "actor_transport_started",
                         "HUMAN_RETURN_TO_WORK_STARTED", "HUMAN_RETURN_TO_WORK_COMPLETED",
                         "HUMAN_RETURN_TO_WORK_INTERRUPTED_FOR_CURRENT_WORK"):
                milestones.append(dict(source=source, event=event, native_seconds=now,
                    actor=actor or ("human" if event in (
                        "pack_claimed", "human_work_started", "semantic_pack_committed",
                        "bag_mark_ready_committed") else None),
                    kind=row.get("purpose", row.get("kind")),
                    object_id=row.get("object_id", row.get("item_id", row.get("bag_id"))),
                    destination=row.get("destination", row.get("zone")),
                    **({"current_choice": row["current_choice"]} if "current_choice" in row else {})))
    for actor in starts:
        starts[actor] = sorted(set(starts[actor]))

    idle = {}
    for actor in ("robot", "human"):
        segments, job_seconds, sampled_idle, corrections = [], Counter(), 0.0, 0.0
        for row, following in zip(frames, frames[1:]):
            t, stop = float(row["native_time_seconds"]), float(following["native_time_seconds"])
            dt = stop - t
            if dt <= 0:
                continue  # Presentation holds do not add native time.
            action = str(row.get(actor + "_action", "UNKNOWN"))
            kind = action.split("|", 1)[0].strip().split(" ", 1)[0]
            job_seconds[kind] += dt
            if action.strip().lower() != "wait | current idle state":
                continue  # Never count Pack/Finish/transport/ReturnToWork as idle.
            sampled_idle += dt
            # Capture can precede dispatch at the same clock. Known task/route
            # starts end the idle interval, even if that frame still says WAIT.
            idx = bisect.bisect_left(starts[actor], t - 1e-7)
            end = stop
            if idx < len(starts[actor]) and starts[actor][idx] < stop + 1e-7:
                end = min(stop, max(t, starts[actor][idx]))
            corrections += stop - end
            if end > t + 1e-9:
                segments.append(dict(start_native=t, end_native=end,
                                     first_tick=row["tick"], last_tick=row["tick"]))
        runs = []
        for segment in segments:
            if runs and abs(runs[-1]["end_native"] - segment["start_native"]) <= 1e-7:
                runs[-1]["end_native"] = segment["end_native"]
                runs[-1]["last_tick"] = segment["last_tick"]
            else:
                runs.append(dict(segment))
        for run in runs:
            run["duration_native_seconds"] = run["end_native"] - run["start_native"]
        total = sum(r["duration_native_seconds"] for r in runs)
        idle[actor] = dict(total_native_seconds=total, run_count=len(runs),
            mean_run_native_seconds=total / len(runs) if runs else 0.0,
            longest_run_native_seconds=max((r["duration_native_seconds"] for r in runs), default=0.0),
            runs=runs, sampled_no_job_label_seconds=sampled_idle,
            removed_pre_dispatch_label_seconds=corrections,
            job_label_native_seconds=dict(job_seconds))

    zones, promotions = {}, []
    for row in private:
        event, obj = row.get("event"), row.get("object_id")
        if event == "transport_claimed" and row.get("purpose") == "SupplyBag" and (
                row.get("destination") == "active_bag_slot" and zones.get(obj) == "bag_waiting_slot"):
            promotions.append(dict(actor=row.get("actor"), bag=obj,
                claim_native_seconds=time_of(row), release_native_seconds=None))
        if event == "transport_release_acknowledged":
            zones[obj] = row.get("zone")
            for promotion in reversed(promotions):
                if promotion["bag"] == obj and promotion["release_native_seconds"] is None:
                    promotion["release_native_seconds"] = time_of(row)
                    break
        if event == "origin_slot_clearance_acknowledged":
            zones[obj] = None

    windows = []
    for label, start, stop in ORIGINAL_WINDOWS:
        selected = [r for r in milestones if start - 1e-7 <= r["native_seconds"] <= stop + 1e-7]
        counts = Counter(": ".join(str(r[k] or "") for k in ("source", "event", "actor", "kind"))
                         for r in selected)
        windows.append(dict(label=label, start_native=start, end_native=stop,
            idle_native_seconds={a: overlaps(idle[a]["runs"], start, stop) for a in idle},
            milestone_counts=dict(counts), milestones=selected))

    packed = [r for r in private if r.get("event") == "semantic_pack_committed"]
    finished = [r for r in private if r.get("event") == "bag_mark_ready_committed"]
    delivered = [r for r in private if r.get("event") == "transport_release_acknowledged"
                 and r.get("purpose") == "DeliverBag" and r.get("zone") == "entrance"]
    standby = [r for r in milestones if r["event"].startswith("HUMAN_RETURN_TO_WORK_")]
    standby_runs = return_to_work_runs(standby)
    fps = manifest.get("fps")
    delta = [b - a for a, b in zip(times, times[1:]) if b > a]
    return dict(episode=str(folder), clock=dict(first_native=times[0], last_native=times[-1],
        elapsed_native_seconds=times[-1] - times[0], metadata_frames=len(frames),
        first_tick=frames[0]["tick"], last_tick=frames[-1]["tick"],
        positive_interval_min=min(delta) if delta else None,
        positive_interval_max=max(delta) if delta else None,
        zero_time_presentation_intervals=sum(b == a for a, b in zip(times, times[1:])),
        recorded_fps=fps,
        encoded_duration_from_manifest_frames_seconds=(manifest.get("frames", len(frames)) / fps
                                                     if isinstance(fps, (int, float)) and fps else None)),
        idle=idle, completion=dict(recorded_status=result.get("status"), recorded_error=result.get("error"),
            recorded_terminal_complete=progress.get("complete"),
            recorded_packed_counts=progress.get("committed_counts"),
            recorded_finished_bags=progress.get("finished_bags"),
            recorded_delivered_bags=progress.get("delivered_bags"),
            packed_event_count=len(packed), packed_unique_items=len({r.get("item_id") for r in packed}),
            finished_event_count=len(finished), finished_unique_bags=len({r.get("bag_id") for r in finished}),
            delivered_event_count=len(delivered), delivered_unique_bags=len({r.get("object_id") for r in delivered}),
            CPU_report_is_not_native_validation=True),
        promotions=promotions, promotion_counts_by_actor=dict(Counter(r["actor"] for r in promotions)),
        return_to_work_events=standby, return_to_work_runs=standby_runs,
        return_to_work_end_counts=dict(Counter(r["end_classification"] for r in standby_runs)),
        return_to_work_closed_job_native_seconds=sum(r["duration_native_seconds"] for r in standby_runs
                                                    if r["recognized_job_end"]),
        return_to_work_scope="A completed or interrupted job is a recognized end; interruption does not prove arrival, and walking earns no task work credit.",
        original_R19_fixed_time_windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline, candidate = summarize_episode(args.baseline), summarize_episode(args.episode)
    target = args.out.resolve()
    if target in {p.resolve() for folder in (args.baseline, args.episode)
                  for p in folder.glob("*") if p.is_file()}:
        raise ValueError("Output must not replace an episode original")
    report = dict(schema="family_saved_pause_comparison_v1",
        scope="Derived saved-log analysis only; no new model, native execution, video decode or hash work.",
        idle_definition="Only WAIT | current idle state. Pack/Finish, transport and ReturnToWork are active. Native clock deltas are integrated; duplicate presentation holds add no native time.",
        sampling_limit="Viewer labels can precede dispatch. Known task/route start events clip those idle intervals; remaining labels are sampled evidence, not continuous collision or optimal-action proof.",
        window_limit="Original R19 fixed time windows are descriptive coordinates, not matched-state causal comparisons with a faster new episode.",
        baseline=baseline, candidate=candidate,
        change={actor: dict(total_idle_native_seconds=candidate["idle"][actor]["total_native_seconds"] - baseline["idle"][actor]["total_native_seconds"],
            longest_idle_native_seconds=candidate["idle"][actor]["longest_run_native_seconds"] - baseline["idle"][actor]["longest_run_native_seconds"])
                for actor in ("robot", "human")})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(report=str(target), change=report["change"],
                         candidate_completion=candidate["completion"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
