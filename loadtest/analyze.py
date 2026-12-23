"""Summarize a load-test run from loadtest/results/<scenario>/.

    uv run --group load python loadtest/analyze.py step        # per-step table + chart
    uv run --group load python loadtest/analyze.py sustained   # per-endpoint table

Prints Markdown tables (pasted into README) and, for the step scenario, writes
loadtest/results/step/step_load.png (also copied to docs/).
"""

import csv
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def docker_cpu_by_second(path: Path) -> dict[str, tuple[float, float]]:
    """HH:MM:SS -> (cpu %, memory MiB)."""
    out = {}
    for row in read_csv(path):
        cpu = num(row["cpu_percent"].rstrip("%"))
        mem_match = re.match(r"([\d.]+)(MiB|GiB)", row["mem_usage"])
        mem = float("nan")
        if mem_match:
            mem = float(mem_match[1]) * (1024 if mem_match[2] == "GiB" else 1)
        out[row["time"]] = (cpu, mem)
    return out


def step_summary(run: Path) -> list[dict[str, float]]:
    history = [r for r in read_csv(run / "locust_stats_history.csv") if r["Name"] == "Aggregated"]
    stats = docker_cpu_by_second(run / "docker_stats.csv")
    by_users: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in history:
        by_users[int(row["User Count"])].append(row)

    steps = []
    for users in sorted(by_users):
        rows = by_users[users]
        if users == 0 or len(rows) < 10:
            continue
        first, last = rows[0], rows[-1]
        t0, t1 = int(first["Timestamp"]), int(last["Timestamp"])
        reqs = num(last["Total Request Count"]) - num(first["Total Request Count"])
        fails = num(last["Total Failure Count"]) - num(first["Total Failure Count"])
        # percentiles in the history file cover a sliding ~10 s window: take the
        # step's last row, i.e. the steady part of the step
        cpu = [
            stats[k][0]
            for ts in range(t0 + 5, t1 + 1)
            if (k := datetime.fromtimestamp(ts).strftime("%H:%M:%S")) in stats
        ]
        mem = [
            stats[k][1]
            for ts in range(t0, t1 + 1)
            if (k := datetime.fromtimestamp(ts).strftime("%H:%M:%S")) in stats
        ]
        steps.append(
            {
                "users": users,
                "rps": reqs / max(t1 - t0, 1),
                "fail_pct": 100 * fails / reqs if reqs else 0.0,
                "p50": num(last["50%"]),
                "p95": num(last["95%"]),
                "p99": num(last["99%"]),
                "cpu": sum(cpu) / len(cpu) if cpu else float("nan"),
                "mem": max(mem) if mem else float("nan"),
            }
        )
    return steps


def print_step_table(steps: list[dict[str, float]]) -> None:
    print("| Пользователи | RPS | p50, мс | p95, мс | p99, мс | Ошибки | CPU контейнера | RAM |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in steps:
        print(
            f"| {s['users']} | {s['rps']:,.0f} | {s['p50']:.0f} | {s['p95']:.0f} | "
            f"{s['p99']:.0f} | {s['fail_pct']:.2f}% | {s['cpu']:.0f}% | {s['mem']:.0f} MiB |"
        )


def plot_steps(steps: list[dict[str, float]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    users = [s["users"] for s in steps]
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": GRID,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, constrained_layout=True)

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)

    ax = axes[0]
    ax.plot(users, [s["rps"] for s in steps], color=SERIES[0], linewidth=2, marker="o", ms=4)
    best = max(s["rps"] for s in steps)
    best_str = f"{best:,.0f}".replace(",", " ")
    style(ax, f"Пропускная способность, запросов/с (макс. {best_str})")
    ax.set_ylim(0, best * 1.15)

    ax = axes[1]
    for color, key in zip(SERIES, ["p50", "p95", "p99"], strict=True):
        ys = [s[key] for s in steps]
        ax.plot(users, ys, color=color, linewidth=2, marker="o", ms=4, label=key)
        ax.annotate(
            key,
            (users[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            color=TEXT,
        )
    style(ax, "Задержка (все запросы), мс")
    ax.set_xlim(users[0] - 8, users[-1] + 20)

    ax = axes[2]
    ax.plot(users, [s["cpu"] for s in steps], color=SERIES[0], linewidth=2, marker="o", ms=4)
    ax.axhline(400, color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate(
        "лимит --cpus 4 = 400%",
        (users[-1], 400),
        textcoords="offset points",
        xytext=(0, -16),
        ha="right",
        color=TEXT_2,
    )
    style(ax, "CPU контейнера, % (100% = 1 ядро)")
    ax.set_ylim(0, 440)
    ax.set_xlabel("Одновременных пользователей (без пауз между запросами)")
    ax.set_xticks(users)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"\nchart: {out}")


def print_endpoint_table(run: Path) -> None:
    rows = read_csv(run / "locust_stats.csv")
    print(
        "| Запрос | Запросов | RPS | p50, мс | p95, мс | p99, мс | p99.9, мс | max, мс | Ошибки |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        name = "**Всего**" if r["Name"] == "Aggregated" else r["Name"]
        reqs = num(r["Request Count"])
        print(
            f"| {name} | {reqs:,.0f} | {num(r['Requests/s']):,.0f} | {r['50%']} | {r['95%']} | "
            f"{r['99%']} | {r['99.9%']} | {num(r['Max Response Time']):.0f} | "
            f"{num(r['Failure Count']):.0f} |"
        )
    stats = docker_cpu_by_second(run / "docker_stats.csv")
    busy = [v for v in stats.values() if v[0] > 50]
    if busy:
        cpu = sum(v[0] for v in busy) / len(busy)
        mem = max(v[1] for v in busy)
        print(f"\nCPU контейнера под нагрузкой: в среднем {cpu:.0f}%, RAM макс. {mem:.0f} MiB")


def main() -> None:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "step"
    run = ROOT / "results" / scenario
    if scenario == "step":
        steps = step_summary(run)
        print_step_table(steps)
        plot_steps(steps, ROOT.parent / "docs" / "step_load.png")
    else:
        print_endpoint_table(run)


if __name__ == "__main__":
    main()
