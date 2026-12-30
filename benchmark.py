"""Small fixed diagnostic set, not a held-out benchmark."""

import argparse
import json
from pathlib import Path

import pandas as pd

from retrieval import Index, ask

CASES = [
    ("2024-12-20", "Что происходило с инфляционными ожиданиями населения?", "html-3"),
    ("2024-10-25", "Как изменился рынок труда и безработица?", "html-5"),
    ("2025-06-06", "Какая ситуация на рынке труда?", "html-7"),
    ("2024-10-25", "Средняя ключевая ставка на 2025 год, прогноз", "rate_avg-2025"),
    ("2024-07-26", "Какой рост ВВП ожидался в 2025 году?", "gdp-2025"),
    ("2025-04-25", "Прогноз на 2025 год, инфляция декабрь к декабрю", "cpi_dec-2025"),
    ("2026-02-13", "Среднегодовая инфляция в 2027 году по прогнозу", "cpi_avg-2027"),
    ("2026-10-23", "Прогноз роста ВВП на 2029 год", "gdp-2029"),
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    idx = Index()
    rows = []
    for date, q, target in CASES:
        hits = idx.search(q, date, k=4)
        ids = [h["id"] for h in hits]
        key = date + "-" + target
        rows.append(
            dict(
                date=date,
                question=q,
                expected=key,
                top=ids[0],
                rank=ids.index(key) + 1 if key in ids else None,
                hit3=key in ids[:3],
            )
        )
    pd.DataFrame(rows).to_csv("results/retrieval.csv", index=False)
    print(len(idx.docs), sum(r["hit3"] for r in rows), len(rows))
    if args.generate:
        results = []
        for date, q, _ in [CASES[0], CASES[3]]:
            hits = idx.search(q, date, k=3)
            result = ask(q, hits)
            results.append(dict(date=date, question=q, verified=result))
        Path("results/answers.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
