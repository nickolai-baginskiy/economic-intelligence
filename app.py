"""Offline dashboard. The research tab additionally needs the extracted corpus."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Economic Intelligence", layout="wide")
st.caption("ECONOMIC INTELLIGENCE   /   БАНК РОССИИ   /   2024–2026")
st.title("Ключевая ставка и прогнозы инфляции")
dec = pd.read_csv("results/decisions.csv")
f = pd.read_csv("results/forecasts.csv")
err = pd.read_csv("results/errors.csv")
signals = pd.read_csv("results/signals.csv").dropna(subset=["hit"])
cols = st.columns(4)
for c, title, val in zip(
    cols,
    [
        "Заседаний",
        "Выпусков прогноза",
        "Ошибка середины диапазона",
        "Совпадений направления",
    ],
    [
        len(dec),
        f.date.nunique(),
        f"{err.abs_error_pp.mean():.2f} п.п.",
        f"{int(signals.hit.sum())} из {len(signals)}",
    ],
):
    c.metric(title, val)
st.caption(
    "Ошибка рассчитана для восьми прогнозов на конец 2024 и 2025 годов. Совпадения учитывают только явные сигналы с известным следующим решением."
)
t1, t2, t3, t4 = st.tabs(["Решения", "Прогнозы", "Поиск по документам", "Проверки"])
with t1:
    fig = go.Figure(
        go.Scatter(
            x=dec.date,
            y=dec.rate,
            line=dict(shape="hv", color="#087e78", width=3),
            mode="lines+markers",
            name="Объявленная ставка",
        )
    )
    for g, color, label, symbol in [
        (1, "#da663c", "Сигнал повышения", "triangle-up"),
        (-1, "#4578ca", "Сигнал снижения", "triangle-down"),
    ]:
        d = dec[dec.guidance == g]
        fig.add_scatter(
            x=d.date,
            y=d.rate,
            text=d.phrase,
            mode="markers",
            name=label,
            marker=dict(size=14, symbol=symbol, color=color),
        )
    fig.update_layout(
        yaxis_title="% годовых", hovermode="x unified", legend_orientation="h"
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Даты соответствуют объявлениям. Сигнал указывает на обсуждаемое направление следующего шага."
    )
    st.dataframe(
        dec,
        column_config={"url": st.column_config.LinkColumn("ЦБ", display_text="Релиз")},
        hide_index=True,
    )
with t2:
    from retrieval import TITLES

    metric = st.selectbox("Показатель", list(TITLES), format_func=TITLES.get)
    year = st.select_slider("Год прогноза", sorted(f.target.unique()), value=2025)
    frame = f[(f.metric == metric) & (f.target == year)]
    fig = go.Figure()
    for col, name in [("lo", "Нижняя граница"), ("hi", "Верхняя граница")]:
        fig.add_scatter(
            x=frame.date,
            y=frame[col],
            mode="lines+markers",
            name=name,
            line_color="#087e78",
            fill="tonexty" if col == "hi" else None,
        )
    if metric == "cpi_dec" and year in err.target.values:
        fact = err[err.target == year].actual.iloc[0]
        fig.add_hline(
            y=fact,
            line_dash="dash",
            line_color="#da663c",
            annotation_text=f"Факт {fact}%",
        )
    fig.update_layout(yaxis_title="%", legend_orientation="h")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "url": st.column_config.LinkColumn("Источник", display_text="PDF")
        },
    )
with t3:
    if not Path("corpus/chunks.jsonl").exists():
        st.info(
            "Для поиска запустите python pipeline.py. При первом запросе загрузятся веса E5."
        )
    else:
        from retrieval import Index, ask

        @st.cache_resource
        def index(version):
            return Index()

        date = st.selectbox("Дата публикации", ["Все"] + dec.date.tolist(), index=8)
        q = st.text_input(
            "Ваш вопрос", "Что происходило с инфляционными ожиданиями населения?"
        )
        gen = st.checkbox("Сформировать ответ в локальной Ollama")
        if st.button("Найти", type="primary") and q.strip():
            hits = index(Path("corpus/chunks.jsonl").stat().st_mtime).search(
                q, None if date == "Все" else date
            )
            if gen and hits:
                try:
                    answer = ask(q, hits)
                    if answer:
                        st.write(answer["answer"])
                        st.caption(
                            answer.get("quote", "Нормализованная строка прогноза, с. 1")
                        )
                        st.link_button("Проверить источник", answer["url"])
                    else:
                        st.warning("Ответ не прошёл проверку цитаты или чисел.")
                except Exception as exc:
                    st.warning(f"Генерация недоступна. {exc}")
            for h in hits:
                st.markdown(f"[{h['id']}]({h['url']})")
                st.write(h["text"])
with t4:
    st.subheader("Проверка результатов поиска")
    st.dataframe(pd.read_csv("results/retrieval.csv"), hide_index=True)
    if Path("results/llm.csv").exists():
        st.subheader("Извлечение решения с помощью локальной модели")
        st.dataframe(pd.read_csv("results/llm.csv"), hide_index=True)
    st.subheader("Источники и контрольные суммы")
    st.dataframe(pd.read_csv("results/manifest.csv"), hide_index=True)
with t1:
    if Path("results/tone.csv").exists():
        tone = pd.read_csv("results/tone.csv")
        st.subheader("Как менялась риторика")
        st.caption(
            "Экспериментальная оценка Qwen. Положительные значения соответствуют давлению в сторону повышения ставки."
        )
        f_tone = go.Figure(
            go.Bar(
                x=tone.date,
                y=tone.tone,
                marker_color=["#da663c" if v > 0 else "#4578ca" for v in tone.tone],
            )
        )
        f_tone.update_layout(
            height=280, margin=dict(t=10, b=10), yaxis_title="Средний балл"
        )
        st.plotly_chart(f_tone, width="stretch")
        st.dataframe(tone, hide_index=True)
