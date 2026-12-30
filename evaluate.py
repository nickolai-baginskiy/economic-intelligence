"""Descriptive one-meeting comparison on identical dates, no fitted coefficients."""

from pathlib import Path
import numpy as np
import pandas as pd


def evaluate():
    tone = pd.read_csv("results/tone.csv")
    d = pd.read_csv("results/decisions.csv").sort_values("date")
    d["next_bp"] = d.change_bp.shift(-1)
    pairs = d.merge(tone[["date", "tone"]], on="date", validate="1:1")
    if len(pairs) != len(d):
        raise ValueError("Incomplete model output")
    pairs = pairs.dropna(subset=["next_bp"]).copy()
    pairs["actual_direction"] = np.sign(pairs.next_bp).astype(int)
    pairs["llm_direction"] = np.sign(pairs.tone).astype(int)
    pairs["repeat"] = np.sign(pairs.change_bp).astype(int)
    pairs["hold"] = 0
    pairs = pairs[
        [
            "date",
            "tone",
            "llm_direction",
            "repeat",
            "hold",
            "actual_direction",
            "next_bp",
        ]
    ]
    pairs.to_csv("results/comparison.csv", index=False)
    rows = []
    for col, name in [
        ("llm_direction", "Знак индекса риторики"),
        ("repeat", "Повтор направления прошлого решения"),
        ("hold", "Сохранение ставки"),
    ]:
        n = int((pairs[col] == pairs.actual_direction).sum())
        rows.append(f"| {name} | {n} из {len(pairs)} | {100 * n / len(pairs):.1f}% |")
    text = (
        """# Риторика и направление следующего решения

Локальная Qwen2.5 1.5B получила первые два содержательных абзаца каждого пресс-релиза без вводного предложения с самим решением. Каждая из шести тем получает балл от −1 до +1. Темы включают инфляцию, спрос, кредит, труд, бюджет и сигнал о будущем решении. Среднее баллов задаёт экспериментальный индекс. Ноль объединяет отсутствие информации и нейтральную оценку.

Положительный знак трактуется как повышение на следующем заседании, отрицательный как снижение, ноль как сохранение. В сравнении используются все 23 пары соседних заседаний, включая паузы. Условное правило из аналитической записки с пропусками оценивается отдельно.

| Правило | Совпадения | Доля |
|---|---:|---:|
"""
        + "\n".join(rows)
        + """

Это ретроспективная проверка на одном коротком отрезке. Соседние решения зависят друг от друга. Результат чувствителен к модели, контексту и инструкции. Модель не проходила независимую проверку на экспертной разметке. Прогностическая пригодность на новых данных не установлена.

[Шесть оценок по датам](tone.csv) · [Сравнение по каждой паре](comparison.csv) · [Промпт](../prompts.yaml)
"""
    )
    Path("results/tone.md").write_text(text, encoding="utf8")
    print(*rows, sep="\n")


if __name__ == "__main__":
    evaluate()
