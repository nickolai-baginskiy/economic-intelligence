"""Client for local inference. Published numbers are always derived from source tables."""

import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
import requests
import yaml
from pydantic import BaseModel

PROMPTS = yaml.safe_load(Path("prompts.yaml").read_text(encoding="utf8"))
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
Score = Literal[-1, 0, 1]


class Stance(BaseModel):
    inflation: Score
    demand: Score
    credit: Score
    labour: Score
    fiscal: Score
    guidance: Score


class Answer(BaseModel):
    source: int
    answer: str
    quote: str


def infer(task, content, schema):
    result = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": MODEL,
            "stream": False,
            "format": schema.model_json_schema(),
            "messages": [
                {"role": "system", "content": PROMPTS[task]},
                {"role": "user", "content": content},
            ],
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": 300,
            },
        },
        timeout=240,
    )
    result.raise_for_status()
    return schema.model_validate_json(result.json()["message"]["content"])


class Fact(BaseModel):
    action: Literal["сохранить", "повысить", "снизить"]
    rate: float


def extract(tone=False):
    dec = pd.read_csv("results/decisions.csv")
    chunks = [
        json.loads(x)
        for x in Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines()
    ]
    rows = []
    for row in dec.itertuples():
        texts = [x["text"] for x in chunks if x["id"].startswith(row.date + "-html-")]
        sentence = texts[0].split("решение ", 1)[-1].split("годовых")[0] + "годовых"
        if tone:
            doc = "\n".join(texts[:2]).split("годовых.", 1)[-1]
            score = infer("stance", doc, Stance).model_dump()
            rows.append(
                dict(
                    date=row.date,
                    model=MODEL,
                    version=PROMPTS["version"],
                    **score,
                    tone=round(sum(score.values()) / len(score), 3),
                )
            )
            print(row.date, rows[-1]["tone"], flush=True)
            continue
        else:
            result = infer("fact", sentence, Fact)
        expected = (
            "повысить"
            if row.change_bp > 0
            else "снизить"
            if row.change_bp < 0
            else "сохранить"
        )
        valid = result.rate == row.rate and result.action == expected
        item = dict(
            date=row.date,
            model=MODEL,
            version=PROMPTS["version"],
            **result.model_dump(),
            reference_action=expected,
            reference_rate=row.rate,
            matches=valid,
        )
        rows.append(item)
        print(row.date, valid, result.rate, flush=True)
    pd.DataFrame(rows).to_csv(
        "results/tone.csv" if tone else "results/llm.csv", index=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--tone", action="store_true")
    extract(parser.parse_args().tone)
