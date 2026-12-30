"""Run without credentials, network or local LLM."""

import unittest
from pathlib import Path

import duckdb
import pandas as pd

from model import Answer
from pipeline import forecast, release
from retrieval import checked


class Snapshot(unittest.TestCase):
    def test_inventory(self):
        manifest = pd.read_csv("results/manifest.csv")
        self.assertEqual(
            manifest.kind.value_counts().to_dict(), dict(html=24, pdf=12, series=1)
        )
        self.assertTrue(manifest.sha256.str.fullmatch("[a-f0-9]{64}").all())
        self.assertTrue(manifest.url.is_unique)

    def test_forecast(self):
        f = pd.read_csv("results/forecasts.csv")
        self.assertEqual(len(f), 168)
        self.assertFalse(f.duplicated(["date", "target", "metric"]).any())
        self.assertTrue((f.lo <= f.hi).all())
        self.assertEqual(f.groupby(["date", "target"]).size().unique().tolist(), [4])
        self.assertEqual(
            f.query(
                'date=="2024-10-25" and metric=="rate_avg" and target==2024'
            ).hi.item(),
            17.5,
        )

    def test_marts(self):
        with duckdb.connect() as db:
            for name in ["decisions", "forecasts", "actuals"]:
                db.register(name, pd.read_csv(f"results/{name}.csv"))
            db.execute(Path("marts.sql").read_text())
            self.assertEqual(
                db.sql("select count(*),sum(hit),count(hit) from signals").fetchall()[
                    0
                ],
                (23, 7, 10),
            )
            self.assertEqual(
                db.sql(
                    "select count(*),sum(covered),max(abs_error_pp) from errors"
                ).fetchall()[0],
                (8, 0, 5.27),
            )
            self.assertEqual(
                db.sql("select count(*) from signals where date>=next_date").fetchall()[
                    0
                ][0],
                0,
            )

    def test_rate(self):
        d = pd.read_csv("results/decisions.csv")
        self.assertTrue(d.date.is_unique and d.date.is_monotonic_increasing)
        self.assertEqual(
            d.rate.diff().mul(100).round()[1:].tolist(), d.change_bp[1:].tolist()
        )

    def test_guardrails(self):
        docs = [
            dict(
                text="Инфляция составила 5%.",
                date="2024-01-01",
                url="test",
                id="date-html-1",
            )
        ]
        a = Answer(source=1, answer="Инфляция составила 5%.", quote=docs[0]["text"])
        self.assertIsNotNone(checked(a, docs, "Инфляция"))
        for change in [
            dict(source=2),
            dict(answer="Инфляция 8%"),
            dict(quote="Другая цитата"),
        ]:
            self.assertIsNone(checked(a.model_copy(update=change), docs, "Инфляция"))

    def test_matches(self):
        df = pd.read_csv("results/llm.csv")
        match = (df.rate == df.reference_rate) & (df.action == df.reference_action)
        self.assertTrue((match == df.matches).all())
        self.assertEqual(len(df), 24)

    @unittest.skipUnless(Path("raw/2024-10-25.pdf").exists(), "local raw data required")
    def test_local_files(self):
        _, data = forecast(Path("raw/2024-10-25.pdf"), 2024)
        self.assertEqual(next(r for r in data if r["metric"] == "rate_avg")["hi"], 17.5)
        self.assertEqual(release(Path("raw/2024-10-25.html"))[1]["change_bp"], 200)


class Tone(unittest.TestCase):
    def test_comparison(self):
        comparison = pd.read_csv("results/comparison.csv")
        self.assertEqual(len(comparison), 23)
        self.assertTrue(comparison.llm_direction.isin([-1, 0, 1]).all())
        self.assertEqual(
            comparison.next_bp.tolist(),
            pd.read_csv("results/decisions.csv").change_bp[1:].tolist(),
        )

    def test_evidence_subject(self):
        doc = dict(
            date="2024-12-20",
            url="test",
            id="date-html-3",
            text="Ожидания аналитиков повысились. Ожидания населения выросли.",
        )
        response = Answer(
            source=1,
            answer="Ожидания населения выросли.",
            quote="Ожидания аналитиков повысились.",
        )
        self.assertEqual(
            checked(response, [doc], "Как изменились ожидания населения?")["quote"],
            "Ожидания населения выросли.",
        )
