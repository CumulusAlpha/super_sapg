"""Plot SAPG batch evaluation metrics against elapsed training time."""

import argparse
import csv
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


WALL_CLOCK = "train_wallclock_hours_from_first_log"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the batch evaluation CSV")
    args = parser.parse_args()

    try:
        with args.csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames or []
            metrics = [
                ("mean_successes", "Mean successes per episode", "#007E83"),
                ("mean_reward", "Mean episode reward", "#325FA8"),
                ("mean_episode_steps", "Mean episode length (steps)", "#B75B27"),
            ]
            if "success_rate" in fields:
                metrics[0] = ("success_rate", "Episode success rate", "#007E83")

            columns = [WALL_CLOCK] + [name for name, _, _ in metrics]
            missing = [name for name in columns if name not in fields]
            if missing:
                parser.error(f"Missing CSV columns: {', '.join(missing)}")

            rows = []
            for row in reader:
                try:
                    values = [float(row[name]) for name in columns]
                except (TypeError, ValueError):
                    parser.error(f"Invalid numeric value on CSV line {reader.line_num}")
                if not all(math.isfinite(value) for value in values):
                    parser.error(f"Non-finite numeric value on CSV line {reader.line_num}")
                if columns[1] == "success_rate" and not 0 <= values[1] <= 1:
                    parser.error(f"success_rate must be a fraction from 0 to 1 on CSV line {reader.line_num}")
                rows.append(values)
    except OSError as error:
        parser.error(str(error))

    if not rows:
        parser.error("CSV contains no evaluation results")

    rows.sort(key=lambda row: row[0])
    hours, *series = zip(*rows)
    figure = Figure(figsize=(9.5, 7.5), constrained_layout=True)
    figure.suptitle("SAPG checkpoint evaluation", fontsize=16, fontweight="bold")
    axes = figure.subplots(len(metrics), 1, sharex=True)
    for axis, (name, label, color), values in zip(axes, metrics, series):
        axis.plot(hours, values, color=color, linewidth=1.7, marker="o", markersize=3)
        axis.set_title(label, loc="left", fontsize=11, fontweight="bold")
        axis.grid(axis="y", color="#DCE2E8")
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        if name == "success_rate":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.set_ylim(0, 1)
    axes[-1].set_xlabel("GPU training wall-clock time since first log (hours)")

    output = args.csv_path.with_name(f"{args.csv_path.stem}_plot.png")
    try:
        figure.savefig(output, dpi=180)
    except OSError as error:
        parser.error(str(error))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
