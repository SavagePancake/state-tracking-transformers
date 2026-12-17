"""Read-only final-suite monitor. Run from the repo root with Python 3.9+."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import time


def forecast(jobs, machines, now, shared=False):
    """Estimate wall time by assigning pending jobs to free slots in manifest order."""
    unfinished = [(j, r) for j, r in jobs if r["status"] != "done"]
    if not unfinished:
        return 0
    if any(r["status"] == "failed" for j, r in unfinished):
        return "retry needed"
    live = {m["name"]: m for m in machines if now - m.get("seen", 0) < 90}
    if not live:
        return "no recent workers"
    if any(r["status"] == "leased" and r["owner"] not in live for j, r in unfinished):
        return "stale lease"

    # Compare like jobs first. Benchmark speed is aggregate across workers.
    speeds = {m["name"]: m["steps_per_second"] / m["workers"]
              for m in machines if m.get("steps_per_second") and m.get("workers")}
    default = median(speeds.values()) if speeds else 1

    def speed(name):
        return speeds.get(name, default)

    def keys(j):
        return [(j.get("setting"), j.get("kind"), j.get("arch")), j.get("arch"), "*"]

    samples = defaultdict(list)
    remaining = {}
    for j, r in jobs:
        if "started" not in r:
            continue
        elapsed = max(0, now - r["started"])
        if r["status"] == "done" and "finished" in r:
            duration = r["finished"] - r["started"]
        elif r["status"] == "leased":
            p = r.get("progress", {})
            fraction = p.get("step", 0) / (p.get("steps") or j.get("steps") or 1)
            if fraction < .05 or fraction >= 1:
                continue
            duration = elapsed / fraction
            remaining[j["id"]] = duration - elapsed
        else:
            continue
        if duration > 0:
            for key in keys(j):
                samples[key].append(duration * speed(r.get("owner")))
    if not samples:
        return "warming up"

    def typical_work(job):
        return next(median(samples[k]) for k in keys(job) if samples[k])

    slots = {name: [0.] * max(1, m.get("workers", 1)) for name, m in live.items()}
    for j, r in unfinished:
        if r["status"] != "leased":
            continue
        name = r["owner"]
        duration = typical_work(j) / speed(name)
        elapsed = max(0, now - r["started"])
        # Evaluation time is unknown, so never count a lease as already complete.
        left = remaining.get(j["id"], max(duration - elapsed, .05 * duration))
        slots[name][slots[name].index(min(slots[name]))] += left
    for j, r in unfinished:
        if r["status"] != "pending":
            continue
        eligible = [n for n in live if live[n].get("heavy_ok")] if not shared and j.get("heavy") else []
        name = min(eligible or live, key=lambda n: (min(slots[n]), -speed(n)))
        work = typical_work(j)
        slots[name][slots[name].index(min(slots[name]))] += work / speed(name)
    return max(map(max, slots.values()))


def throughput(rows, now):
    """Aggregate optimizer steps / union of busy wall-clock intervals per host."""
    periods = defaultdict(list)
    for j, r in rows:
        if not r.get("owner") or "started" not in r or r.get("attempts", 1) != 1:
            continue
        if r["status"] == "done":
            stop, steps = r.get("finished"), j.get("steps")
        elif r["status"] == "leased":
            stop, steps = now, r.get("progress", {}).get("step", 0)
        else:
            continue
        if stop and stop > r["started"] and steps is not None:
            periods[r["owner"]].append((r["started"], stop, steps))
    rates = {}
    for owner, intervals in periods.items():
        end = busy = count = 0
        for start, stop, steps in sorted(intervals):
            busy += max(0, stop - max(end, start))
            end = max(end, stop)
            count += steps
        if busy and count:
            rates[owner] = count / busy
    return rates


def snapshot(state, now=None):
    """Project the private queue into public status fields. Never export claim tokens."""
    now = time.time() if now is None else now
    machines = [{k:v for k,v in m.items() if k != "client_id"} for m in state["machines"].values()]
    groups = defaultdict(list)
    counts, running, failed = {}, [], []
    done = Counter()
    for j in state["manifest"]:
        r = state["jobs"][j["id"]]
        group = j["group"]
        groups[group].append((j, r))
        c = counts.setdefault(group, dict(pending=0, leased=0, done=0, failed=0))
        c[r["status"]] += 1
        if r["status"] == "done":
            done[r.get("owner") or "Unassigned"] += 1
        elif r["status"] == "leased":
            running.append({"id": j["id"], "owner": r["owner"], "progress": r.get("progress", {})})
        elif r["status"] == "failed":
            failed.append({"id": j["id"], "error": r.get("error")})
    rows = {j["id"]:(j,r) for group in groups.values() for j,r in group}
    ordered = [rows[uid] for uid in state.get("order", rows)]
    recent = {m["name"] for m in machines if now - m.get("seen", 0) < 90}
    rates = throughput([(j,r) for j,r in ordered if r["status"] != "leased" or r.get("owner") in recent], now)
    if state.get("shared"):
        eta = {"overall": forecast(ordered, machines, now, shared=True)}
    else:
        eta = {g: forecast(batch, [m for m in machines if m.get("group") == g], now)
               for g, batch in groups.items()}
    return dict(counts=counts, machines=machines, running=running, failed=failed,
                completed_by=dict(done), avg_steps_per_second=rates, eta_seconds=eta, as_of=now)


def duration(seconds):
    if isinstance(seconds, str):
        return seconds
    if seconds == 0:
        return "finished"
    h, m = divmod(math.ceil(seconds / 60), 60)
    return f"~{h}h {m:02d}m" if h else f"~{m}m"


def render(s, width=80, color=True):
    def paint(value, code):
        return f"\033[{code}m{value}\033[0m" if color else value

    now = s.get("as_of", time.time())
    counts = s["counts"]
    totals = sum((Counter(c) for c in counts.values()), Counter())
    total, done = sum(totals.values()), totals["done"]
    frac = done / total if total else 0
    length = min(58, max(8, width - 22))
    green = min(length - 1, max(1, round(length * frac))) if 0 < frac < 1 else round(length * frac)
    bar = paint("█" * green, 92) + paint(("█" if color else "░") * (length - green), 91)
    lines = [paint("STT  /  FINAL SUITE", "1;96") + time.strftime("     %H:%M:%S", time.localtime(now)),
             f"{done}/{total} jobs   " + paint(f"{frac:.1%} done", 92)
             + "   " + paint(f"{1-frac:.1%} left", 91), bar,
             f"{totals['leased']} running   {totals['pending']} queued   {totals['failed']} failed", ""]
    eta = s.get("eta_seconds", {})
    times = [eta["overall"]] if "overall" in eta else [eta.get(g, "unavailable") for g in counts]
    problem = next((v for v in times if isinstance(v, str)), None)
    if totals["failed"]:
        problem = "retry failed jobs"
    overall = problem or max(times, default=0)
    finish = ""
    if isinstance(overall, (float, int)) and overall > 0:
        finish = datetime.fromtimestamp(now + overall).strftime("   finish ~%a %H:%M")
    lines.append(paint("ETA  " + duration(overall) + finish, "1"))
    for group, c in counts.items():
        estimate = "" if "overall" in eta else "   " + duration(eta.get(group, "unavailable"))
        lines.append(f"{group.title():8} {c['done']:3}/{sum(c.values()):<3}   "
                     f"{c['leased']:2} running{estimate}")

    live = Counter(r["owner"] for r in s["running"])
    wins = s.get("completed_by", {})
    profiles = {m["name"]: m for m in s["machines"]}
    names = set(profiles) | set(wins) | set(live)
    chart = 9 if width >= 70 and wins else 0
    size = max(10, min(width - 40 - chart, 30))
    best = max(wins.values(), default=0)
    lines.extend(["", paint("LEADERBOARD  /  completed jobs", "1;96"),
                  f"     {'Machine':<{size}} {'Avg step/s':>10} {'Done':>4}{' ' * chart}  {'Busy':>5}  Last seen"])
    for rank, name in enumerate(sorted(names, key=lambda n: (-wins.get(n, 0), n)), 1):
        m = profiles.get(name, {})
        age = max(0, now - m.get("seen", now))
        seen = ("now" if age < 20 else f"{int(age)}s" if age < 90 else f"{int(age//60)}m ago") if m else "-"
        label = m.get("display",name).removesuffix(".local")
        if "machine" in m:
            label = label.removeprefix(f"machine{m['machine']}-")
        label = "".join(c if c.isprintable() else "?" for c in label)
        if len(label) > size:
            label = label[:size-1] + "…"
        score = wins.get(name, 0) if "completed_by" in s else "-"
        busy = f"{live[name]}/{m.get('workers', '?')}"
        place = f"#{rank}" if "completed_by" in s else "-"
        strip = ""
        if chart:
            filled = max(1, round(8 * score / best)) if score else 0
            strip = " " + "▰" * filled + "·" * (8 - filled)
        rate = s.get("avg_steps_per_second", {}).get(name)
        avg = f"{rate:.2f}" if rate is not None else "-"
        line = f"{place:<4} {label:<{size}} {avg:>10} {score:>4}{strip}  {busy:>5}  {seen}"
        lines.append(paint(line, "1;93") if best and score == best else line)
    if not names:
        lines.append("Waiting for workers…")
    if "completed_by" not in s:
        lines.append("Older server. Run status without --url on the coordinator for wins and ETA.")
    if s["failed"]:
        lines.append(paint("Failed jobs", "1;91"))
        lines.extend("  " + f["id"] for f in s["failed"][:3])
        if len(s["failed"]) > 3:
            lines.append(f"  + {len(s['failed'])-3} more")
    return "\n".join(lines)


def monitor(root, watch=0, remote=None, raw=False, summary=False, no_color=False):
    tty = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
    refresh = tty and watch and not raw
    color = tty and not no_color and "NO_COLOR" not in os.environ
    while True:
        try:
            if remote:
                s = remote("/status")
            else:
                s = snapshot(json.loads((root / "queue.json").read_text()))
            frame = json.dumps(s, indent=2) if raw else render(s, shutil.get_terminal_size().columns, color)
            if summary:
                frame += "\n" + (remote("/summary")["markdown"] if remote else (root / "summary.md").read_text())
        except FileNotFoundError as e:
            raise SystemExit(f"Missing {e.filename}. Run on the coordinator or specify --dir.") from e
        except OSError as e:
            if not watch:
                raise SystemExit(str(e)) from e
            frame = f"Status unavailable ({e}). Retrying in {watch}s…"
        if refresh:
            frame = "\033[H\033[2J" + frame + f"\n\nRefresh {watch}s   Ctrl-C closes this view"
        print(frame, flush=True)
        if not watch:
            return
        time.sleep(watch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path(".cache/final_coordinator"))
    p.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    p.add_argument("--no-color", action="store_true")
    a = p.parse_args()
    if a.watch < 0:
        p.error("--watch must be nonnegative")
    try:
        monitor(a.dir, a.watch, no_color=a.no_color)
    except KeyboardInterrupt:
        pass
