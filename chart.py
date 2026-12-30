"""Render a self-contained, GitHub-compatible SVG from the error mart."""

from pathlib import Path

import pandas as pd

data = pd.read_csv("results/errors.csv")
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="468" viewBox="0 0 1040 468">',
    '<rect width="1040" height="468" rx="18" fill="#f3f6fa"/>',
    '<g font-family="DejaVu Sans, Arial, sans-serif">',
]


def text(x, y, label, size=15, color="#18324b", weight=400, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{label}</text>'
    )


def line(x, y, x2, y2, c, w=1, dash="none"):
    svg.append(
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}" stroke-linecap="round"/>'
    )


def fmt(n):
    return f"{n:.2f}".replace(".", ",")


text(34, 43, "Как менялся прогноз инфляции на конец года", 25, weight=700)
text(34, 73, "Банк России   /   Декабрь к декабрю предыдущего года, %", 15, "#52657b")
line(708, 40, 733, 40, "#00877c", 8)
text(745, 45, "Прогноз")
line(858, 40, 895, 40, "#cf5937", 3, "6 4")
text(905, 45, "Факт")
y = lambda n: round(383 - (n - 4) * 39, 2)
for i, (year, rows) in enumerate(data.groupby("target")):
    x = 69 + 490 * i
    text(x, 118, year, 21, weight=700)
    for n in range(4, 11, 2):
        line(x, y(n), x + 408, y(n), "#d5dee6")
        text(x - 12, y(n) + 5, n, 13, "#607589", anchor="end")
    fact = rows.actual.iloc[0]
    line(x, y(fact), x + 408, y(fact), "#cf5937", 2.5, "7 5")
    text(x + 405, y(fact) - 9, fmt(fact), 15, "#be4c2b", 700, "end")
    for j, row in enumerate(rows.itertuples()):
        cx = x + 42 + 97 * j
        line(cx, y(row.lo), cx, y(row.hi), "#00877c", 13)
        text(
            cx,
            y(row.hi) - 15,
            f"{row.lo:g}–{row.hi:g}".replace(".", ","),
            14,
            "#00695e",
            600,
            "middle",
        )
        text(cx, 416, ["Фев", "Апр", "Июл", "Окт"][j], 14, "#53677a", anchor="middle")
text(
    34,
    451,
    "Источник: среднесрочные прогнозы и ряд годовой инфляции Банка России",
    13,
    "#607589",
)
Path("results/forecast.svg").write_text(
    "\n".join(svg + ["</g></svg>"]), encoding="utf8"
)
