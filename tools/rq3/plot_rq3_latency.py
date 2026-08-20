"""Create a preview box plot from the 180-turn RQ3 latency traces."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns


MODEL_DIRS = {
    "Qwen3-1.7B": "qwen3__1.7b",
    "Llama3.2-3B": "llama3.2__3b",
    "Gemma4-E2B": "gemma4__e2b",
    "Gemma4-E4B": "gemma4__e4b",
    "Granite4-3B": "granite4__3b",
}
MODEL_ORDER = list(MODEL_DIRS)
METHOD_ORDER = ["CPrivacy", "Papillon", "PrivGate"]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect_rows(run_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, model_dir in MODEL_DIRS.items():
        baseline_records = read_jsonl(run_dir / model_dir / "baseline_records.jsonl")
        privgate_records = read_jsonl(run_dir / model_dir / "privgate_records.jsonl")
        if len(baseline_records) != 30 or len(privgate_records) != 30:
            raise ValueError(f"Expected 30 conversations for {model}")

        for record in baseline_records:
            for turn in record["turns"]:
                for method, key in (("CPrivacy", "cprivacy"), ("Papillon", "papillon")):
                    rows.append(
                        {
                            "model": model,
                            "method": method,
                            "latency_s": float(turn[key]["latency_s"]),
                        }
                    )
        for record in privgate_records:
            for turn in record["turns"]:
                rows.append(
                    {
                        "model": model,
                        "method": "PrivGate",
                        "latency_s": float(turn["privgate"]["latency_s"]),
                    }
                )

    data = pd.DataFrame(rows)
    counts = data.groupby(["model", "method"], observed=True).size()
    if not (counts == 180).all() or len(counts) != 15:
        raise ValueError(f"Unexpected observation counts:\n{counts}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the RQ3 latency distributions.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", default="latency_boxplot")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    data = collect_rows(run_dir)
    data["model"] = pd.Categorical(data["model"], MODEL_ORDER, ordered=True)
    data["method"] = pd.Categorical(data["method"], METHOD_ORDER, ordered=True)
    data = data.sort_values(["model", "method"])
    data.to_csv(run_dir / "latency_boxplot_data.csv", index=False)
    statistics = (
        data.groupby(["model", "method"], observed=True)["latency_s"]
        .agg(
            mean_s="mean",
            median_s="median",
            upper_quartile_s=lambda values: values.quantile(0.75),
        )
        .reset_index()
    )
    statistics.to_csv(run_dir / "latency_boxplot_mean_median.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper")
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    palette = {
        "CPrivacy": "#6C8EBF",
        "Papillon": "#E69F63",
        "PrivGate": "#7FB685",
    }
    sns.boxplot(
        data=data,
        x="model",
        y="latency_s",
        hue="method",
        order=MODEL_ORDER,
        hue_order=METHOD_ORDER,
        palette=palette,
        width=0.72,
        linewidth=0.9,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#30343B",
            "markersize": 4.0,
            "markeredgewidth": 0.9,
        },
        medianprops={"color": "#30343B", "linewidth": 1.4},
        fliersize=1.5,
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": "#4B5563",
            "markersize": 2.2,
            "markeredgewidth": 0.45,
            "alpha": 0.45,
        },
        ax=axis,
    )
    axis.set_ylim(0, 6)
    axis.set_yticks([0, 1, 2, 3, 4, 5, 6])
    axis.set_xlabel("")
    axis.set_ylabel("Protection latency (s)", fontsize=13)
    axis.tick_params(axis="both", labelsize=12)
    handles, labels = axis.get_legend_handles_labels()
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="D",
                markerfacecolor="white",
                markeredgecolor="#30343B",
                markeredgewidth=0.9,
                markersize=4.0,
                linestyle="none",
            ),
            Line2D([0], [0], color="#30343B", linewidth=1.4),
        ]
    )
    labels.extend(["Mean", "Median"])
    axis.legend(
        handles,
        labels,
        frameon=False,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0,
        columnspacing=1.0,
        handletextpad=0.45,
        fontsize=12,
    )
    model_positions = {model: index for index, model in enumerate(MODEL_ORDER)}
    method_offsets = dict(zip(METHOD_ORDER, (-0.24, 0.0, 0.24), strict=True))
    for row in statistics.itertuples(index=False):
        x_position = model_positions[str(row.model)] + method_offsets[str(row.method)]
        label_style = {
            "textcoords": "offset points",
            "ha": "left",
            "fontsize": 10.2,
            "color": "#30343B",
            "bbox": {
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.78,
                "pad": 0.18,
            },
        }
        axis.annotate(
            f"{row.mean_s:.2f}",
            xy=(x_position, row.mean_s),
            xytext=(4, 4),
            va="bottom",
            **label_style,
        )
        axis.annotate(
            f"{row.median_s:.2f}",
            xy=(x_position, row.median_s),
            xytext=(4, -4),
            va="top",
            **label_style,
        )
    axis.grid(axis="y", linewidth=0.45, alpha=0.45)
    axis.grid(axis="x", visible=False)
    sns.despine(ax=axis)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(
        run_dir / f"{args.output_prefix}.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        run_dir / f"{args.output_prefix}.png",
        dpi=240,
        bbox_inches="tight",
    )
    figure.savefig(
        run_dir / f"{args.output_prefix}.svg",
        bbox_inches="tight",
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
