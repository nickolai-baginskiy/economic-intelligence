"""Rebuild the public snapshot from the official Bank of Russia publications."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import duckdb
import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = Path("raw")
OUT = Path("results")
CORPUS = Path("corpus")
CPI = "https://www.cbr.ru/hd_base/infl/?UniDbQuery.Posted=True&UniDbQuery.From=01.01.2024&UniDbQuery.To=31.12.2025"
ARCHIVE = "https://www.cbr.ru/dkp/mp_dec/decision_key_rate/"
LABELS = {
    "cpi_dec": "Инфляция, в %, декабрь",
    "cpi_avg": "Инфляция, в среднем",
    "rate_avg": "Ключевая ставка, в среднем",
    "gdp": "Валовой внутренний продукт",
}
SESSION = requests.Session()
SESSION.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
        )
    ),
)


def obtain(path, url, refresh=False):
    if refresh or not path.exists():
        r = SESSION.get(url, timeout=40)
        r.raise_for_status()
        if path.suffix == ".pdf" and not r.content.startswith(b"%PDF"):
            raise ValueError(f"Unexpected file at {url}")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def html(path):
    return BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")


def release(path):
    soup = html(path)
    title = " ".join(soup.h1.get_text().split())
    paragraphs = [
        " ".join(p.get_text().split())
        for p in soup.select(".landing-text p")
        if p.text.strip()
    ]
    decision = re.search(
        r"(сохранить|повысить|снизить) ключевую ставку .*?(\d+,\d+)%", title
    )
    if (
        not decision
        or decision[2] not in paragraphs[0]
        or decision[1] not in paragraphs[0]
    ):
        raise ValueError(f"Headline/body mismatch: {path}")
    bp = re.search(r"на (\d+) б\.", title)
    change = (
        0
        if decision[1] == "сохранить"
        else int(bp[1]) * (1 if decision[1] == "повысить" else -1)
    )
    # Explicit forward guidance, not current decision or inflation commentary.
    guidance = re.search(
        r"(?:допускает|будет оценивать)[^.]{0,110}?(повышения|снижения) ключевой ставки[^.]*",
        " ".join(paragraphs[:3]),
    )
    direction = {"повышения": 1, "снижения": -1}[guidance[1]] if guidance else 0
    return paragraphs, dict(
        rate=float(decision[2].replace(",", ".")),
        change_bp=change,
        guidance=direction,
        phrase=guidance[0][:85] if guidance else "",
    )


def forecast(path, year):
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "1", "-l", "1", str(path), "-"]
    ).decode()
    lines = [" ".join(x.split()) for x in text.splitlines() if x.strip()]
    rows = []
    for metric, prefix in LABELS.items():
        (line,) = [l for l in lines if l.startswith(prefix)]
        # Superscript 1 is flattened into the first forecast of the average rate.
        cells = re.findall(r"\d+,\d+(?:[–-]\d+,\d+)?", line)[1:]
        if len(cells) not in (3, 4):
            raise ValueError((path, line))
        for offset, cell in enumerate(cells):
            if metric == "rate_avg" and offset == 0:
                cell = re.sub(r"(,\d)1$", r"\1", cell)
            if not re.fullmatch(r"\d+,\d(?:[–-]\d+,\d)?", cell):
                raise ValueError((path, cell))
            bounds = [float(v.replace(",", ".")) for v in re.split("[–-]", cell)]
            if bounds[0] > bounds[-1]:
                raise ValueError(cell)
            rows.append(
                dict(metric=metric, target=year + offset, lo=bounds[0], hi=bounds[-1])
            )
    if len({r["target"] for r in rows}) * 4 != len(rows):
        raise ValueError(path)
    return lines, rows


def actuals():
    rows = []
    for tr in html(RAW / "cpi").select("tr"):
        cells = [x.get_text(strip=True) for x in tr.select("td")]
        if cells and cells[0] in ("12.2024", "12.2025"):
            rows.append(
                dict(
                    target=int(cells[0][-4:]),
                    actual=float(cells[2].replace(",", ".")),
                    url=CPI,
                )
            )
    if sorted(x["target"] for x in rows) != [2024, 2025]:
        raise ValueError("Missing December CPI")
    return pd.DataFrame(rows)


def build(refresh=False):
    for directory in (RAW, OUT, CORPUS):
        directory.mkdir(exist_ok=True)
    sources = pd.read_csv("data/sources.csv")
    if sources.duplicated(["date", "kind"]).any():
        raise ValueError("Duplicate document")
    decisions, forecasts, chunks, manifest = [], [], [], []
    for date, kind, url in sources.itertuples(index=False, name=None):
        path = RAW / f"{date}.{kind}"
        meta = dict(date=date, kind=kind, url=url, sha256=obtain(path, url, refresh))
        manifest.append(meta)
        if kind == "html":
            lines, fields = release(path)
            decisions.append(dict(date=date, **fields, url=url))
        else:
            lines, rows = forecast(path, int(date[:4]))
            forecasts.extend(dict(date=date, **row, url=url) for row in rows)
        (CORPUS / f"{path.name}.md").write_text(
            "---\n" + yaml.safe_dump(meta) + "---\n\n" + "\n\n".join(lines),
            encoding="utf8",
        )
        for i, line in enumerate(lines, 1):
            chunks.append(dict(id=f"{date}-{kind}-{i}", date=date, url=url, text=line))
    manifest.append(
        dict(
            date="2025-12-31",
            kind="series",
            url=CPI,
            sha256=obtain(RAW / "cpi", CPI, refresh),
        )
    )
    (CORPUS / "chunks.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in chunks),
        encoding="utf8",
    )
    dec = pd.DataFrame(decisions).sort_values("date")
    if (dec.rate.diff().mul(100).round().iloc[1:] != dec.change_bp.iloc[1:]).any():
        raise ValueError("Inconsistent rate path")
    with duckdb.connect("economic.duckdb") as db:
        for name, frame in [
            ("decisions", dec),
            ("forecasts", pd.DataFrame(forecasts)),
            ("actuals", actuals()),
            ("manifest", pd.DataFrame(manifest)),
        ]:
            db.register("src", frame)
            db.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM src")
        db.execute(Path("marts.sql").read_text())
        for name in [
            "decisions",
            "forecasts",
            "actuals",
            "manifest",
            "errors",
            "signals",
        ]:
            order = "1,2,3" if name == "forecasts" else "1,2"
            for fmt in ("csv", "parquet"):
                options = "FORMAT CSV, HEADER" if fmt == "csv" else "FORMAT PARQUET"
                db.execute(
                    f"COPY (SELECT * FROM {name} ORDER BY {order}) TO 'results/{name}.{fmt}' ({options})"
                )
        print(db.sql("select * exclude(url) from errors order by date"))
        print(db.sql("select guidance,count(*), sum(hit) from signals group by 1"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    build(parser.parse_args().refresh)
