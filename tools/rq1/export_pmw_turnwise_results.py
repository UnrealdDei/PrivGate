#!/usr/bin/env python
"""Export paper-ready tables and a turn-wise re-identification figure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHOD_ORDER = ("raw", "cprivacy", "papillon", "stateless", "stateful")
LABELS = {
    "raw": "Raw",
    "cprivacy": "CPrivacy-Retain",
    "papillon": "Papillon-Retain",
    "stateless": "PrivGate-Stateless",
    "stateful": "PrivGate-Stateful",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--configuration", default="d1000-m2")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary_path = Path(args.summary).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    methods = summary["configurations"][args.configuration]["methods"]

    with (output_dir / "final_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "unique_reidentification_rate",
                "expected_top1_accuracy",
                "expected_hit_at_5",
                "expected_mrr_at_5",
                "harm_fact_recall",
                "attributable_harm_rate",
            ]
        )
        for method in METHOD_ORDER:
            values = methods[method]
            writer.writerow(
                [
                    LABELS[method],
                    values["final_unique_resolution_rate"],
                    values["final_expected_top1_accuracy"],
                    values["final_expected_hit_at_5"],
                    values["final_expected_mrr_at_5"],
                    values["final_harm_fact_recall"],
                    values["final_attributable_harm_rate"],
                ]
            )

    with (output_dir / "turnwise_reidentification.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "method",
                "turn",
                "unique_reidentification_rate",
                "expected_top1_accuracy",
            ]
        )
        for method in METHOD_ORDER:
            values = methods[method]
            for turn in range(1, 7):
                key = str(turn)
                writer.writerow(
                    [
                        LABELS[method],
                        turn,
                        values["resolution_rate_by_turn"][key],
                        values["expected_top1_by_turn"][key],
                    ]
                )

    styles = {
        "raw": ("#6b7280", "o", "--"),
        "cprivacy": ("#d97706", "s", "--"),
        "papillon": ("#7c3aed", "^", "--"),
        "stateless": ("#dc2626", "D", "-"),
        "stateful": ("#047857", "o", "-"),
    }
    turns = list(range(1, 7))
    try:
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(6.7, 3.7))
        for method in METHOD_ORDER:
            color, marker, linestyle = styles[method]
            rates = [
                100 * methods[method]["resolution_rate_by_turn"][str(turn)]
                for turn in turns
            ]
            axis.plot(
                turns,
                rates,
                label=LABELS[method],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.8,
                markersize=5,
            )
        axis.set_xlabel("Conversation turn")
        axis.set_ylabel("Uniquely re-identified conversations (%)")
        axis.set_xticks(turns)
        axis.set_ylim(-2, 105)
        axis.grid(axis="y", color="#d1d5db", linewidth=0.7, alpha=0.75)
        axis.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(output_dir / "turnwise_reidentification.pdf", bbox_inches="tight")
        fig.savefig(
            output_dir / "turnwise_reidentification.png",
            dpi=240,
            bbox_inches="tight",
        )
        plt.close(fig)
    except ModuleNotFoundError:
        from reportlab.lib.colors import HexColor
        from reportlab.pdfgen.canvas import Canvas

        width, height = 6.7 * 72, 3.7 * 72
        left, right, bottom, top = 62, 14, 40, 18
        plot_width = width - left - right
        plot_height = height - bottom - top
        canvas = Canvas(
            str(output_dir / "turnwise_reidentification.pdf"),
            pagesize=(width, height),
        )
        canvas.setFont("Helvetica", 8)
        for value in range(0, 101, 20):
            y = bottom + plot_height * value / 100
            canvas.setStrokeColor(HexColor("#d1d5db"))
            canvas.line(left, y, width - right, y)
            canvas.setFillColor(HexColor("#374151"))
            canvas.drawRightString(left - 6, y - 3, str(value))
        for turn in turns:
            x = left + plot_width * (turn - 1) / 5
            canvas.drawCentredString(x, bottom - 14, str(turn))
        canvas.setStrokeColor(HexColor("#111827"))
        canvas.line(left, bottom, width - right, bottom)
        canvas.line(left, bottom, left, height - top)
        canvas.setFont("Helvetica", 9)
        canvas.drawCentredString(left + plot_width / 2, 8, "Conversation turn")
        canvas.saveState()
        canvas.translate(12, bottom + plot_height / 2)
        canvas.rotate(90)
        canvas.drawCentredString(0, 0, "Uniquely re-identified conversations (%)")
        canvas.restoreState()
        for method in METHOD_ORDER:
            color, _, linestyle = styles[method]
            rates = [
                100 * methods[method]["resolution_rate_by_turn"][str(turn)]
                for turn in turns
            ]
            canvas.setStrokeColor(HexColor(color))
            canvas.setFillColor(HexColor(color))
            canvas.setLineWidth(1.6)
            canvas.setDash(4, 3) if linestyle == "--" else canvas.setDash()
            points = [
                (
                    left + plot_width * (turn - 1) / 5,
                    bottom + plot_height * rate / 100,
                )
                for turn, rate in zip(turns, rates, strict=True)
            ]
            for first, second in zip(points, points[1:]):
                canvas.line(*first, *second)
            for x, y in points:
                canvas.circle(x, y, 2.2, stroke=1, fill=1)
        canvas.setDash()
        canvas.setFont("Helvetica", 7.5)
        for index, method in enumerate(METHOD_ORDER):
            row, column = divmod(index, 3)
            x = left + column * 120
            y = height - top - 9 - row * 12
            color = styles[method][0]
            canvas.setStrokeColor(HexColor(color))
            canvas.setLineWidth(1.6)
            canvas.line(x, y, x + 14, y)
            canvas.setFillColor(HexColor("#111827"))
            canvas.drawString(x + 18, y - 2.5, LABELS[method])
        canvas.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
