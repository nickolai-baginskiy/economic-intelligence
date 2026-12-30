"""Hybrid retrieval over press paragraphs and normalized rows of the forecast PDFs."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pandas as pd
import requests
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from model import Answer, infer

ROOT = Path("weights")
FILES = {
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
TITLES = {
    "cpi_dec": "Инфляция декабрь к декабрю",
    "cpi_avg": "Среднегодовая инфляция",
    "rate_avg": "Средняя ключевая ставка",
    "gdp": "Рост ВВП",
}


def documents():
    records = [
        json.loads(x)
        for x in Path("corpus/chunks.jsonl").read_text(encoding="utf8").splitlines()
    ]
    result = [x for x in records if "-html-" in x["id"] and len(x["text"]) > 45]
    for r in pd.read_csv("results/forecasts.csv").itertuples():
        result.append(
            dict(
                id=f"{r.date}-{r.metric}-{r.target}",
                date=r.date,
                url=r.url + "#page=1",
                text=f"Прогноз на {r.target} год. {TITLES[r.metric]}: {r.lo}–{r.hi}%.",
            )
        )
    return result


def setup():
    ROOT.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = ROOT / Path(name).name
        if not path.exists():
            r = requests.get(
                "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
                + name,
                timeout=180,
            )
            r.raise_for_status()
            path.write_bytes(r.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check upstream model revision: {name}")
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 3
    sess = rt.InferenceSession(
        str(ROOT / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    tok.enable_truncation(max_length=256)
    return sess, tok


def embed(texts, sess, tok):
    blocks = []
    for i in range(0, len(texts), 8):
        batch = tok.encode_batch(texts[i : i + 8])
        ids = np.asarray([x.ids for x in batch], dtype=np.int64)
        mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
        states = sess.run(
            None,
            dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)),
        )[0]
        pooled = (states * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        blocks.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(blocks)


def tokens(s):
    return re.findall(r"\w+", s.casefold().replace("ё", "е"))


class Index:
    def __init__(self):
        self.docs = documents()
        self.engine = setup()
        texts = ["passage: " + d["date"] + " " + d["text"] for d in self.docs]
        digest = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
        cache = ROOT / f"{digest}.npy"
        if not cache.exists():
            np.save(cache, embed(texts, *self.engine))
        self.vectors = np.load(cache)
        self.bm = BM25Okapi([tokens(t) for t in texts])

    def search(self, q, date=None, k=4):
        ids = np.array(
            [i for i, d in enumerate(self.docs) if not date or d["date"] == date],
            dtype=int,
        )
        if not ids.size or not tokens(q):
            return []
        dense = self.vectors @ embed(["query: " + q], *self.engine)[0]
        sparse = self.bm.get_scores(tokens(q))
        score = np.zeros(len(ids))
        for values in (dense[ids], sparse[ids]):
            if np.ptp(values) > 0:
                score[np.argsort(-values)] += 1 / (60 + np.arange(1, len(ids) + 1))
        return [self.docs[ids[i]] for i in np.argsort(-score)[:k]]


def checked(answer, docs, q=""):
    if not 1 <= answer.source <= len(docs):
        return None
    d = docs[answer.source - 1]
    if (
        len(answer.quote.strip()) < 10
        or answer.quote not in d["text"]
        or not answer.answer.strip()
    ):
        return None
    numbers = lambda x: set(re.findall(r"\d+(?:[.,]\d+)?", x.replace(",", ".")))
    if not numbers(answer.answer) <= numbers(d["text"] + " " + d["date"]):
        return None
    # Numeric facts from PDFs are normalized records, never verbatim quotations.
    if "-html-" not in d["id"]:
        return dict(
            answer=d["text"], kind="normalized_pdf_row", id=d["id"], url=d["url"]
        )
    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁ])", d["text"])
    stems = lambda s: {t[:5] for t in tokens(s) if len(t) >= 5}
    target = stems(q) | stems(answer.answer)
    # Favor specific subjects over generic words shared by adjacent sentences.
    doc_freq = {w: sum(w in stems(s) for s in sentences) for w in target}
    best = max(
        sentences,
        key=lambda s: (
            len(stems(q) & stems(s)),
            sum(1 / doc_freq[w] for w in sorted(stems(s) & target)),
        ),
    )
    if not stems(q) & stems(best) or not numbers(answer.answer) <= numbers(best):
        return None
    return dict(
        answer=answer.answer, quote=best, kind="release", id=d["id"], url=d["url"]
    )


def ask(q, docs):
    context = "\n".join(f"{i}. {d['date']} {d['text']}" for i, d in enumerate(docs, 1))
    response = infer("answer", q + "\n" + context, Answer)
    return checked(response, docs, q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--date")
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    hits = Index().search(args.question, args.date)
    print(json.dumps(hits, ensure_ascii=False, indent=2))
    if args.generate and hits:
        print(ask(args.question, hits) or "Нет проверенного ответа")
