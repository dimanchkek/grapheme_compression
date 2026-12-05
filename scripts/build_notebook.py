#!/usr/bin/env python3
"""Build and execute ``notebooks/analysis.ipynb`` from stored results.

The notebook is a build artifact: cells live here so that the source is
reviewable as plain Python, cell ids are deterministic, and re-running the
builder never produces a spurious diff. Execution needs no GPU — every number
is recomputed from ``eval/results/eval_models.jsonl``.

Usage:
    python scripts/build_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec import config  # noqa: E402

OUTPUT = config.NOTEBOOKS_DIR / "analysis.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# LoRA против полного дообучения T5: анализ результатов

Зачётное исследование по курсу «Архитектура LLM». Ноутбук пересчитывает все
числа из §3 README по сохранённым per-example записям
`eval/results/eval_models.jsonl`; GPU и обучение не нужны.

**Что здесь проверяется.** Два режима адаптации `cointegrated/rut5-base`
отличаются только тем, какие веса обновляются: LoRA (9 240 576 параметров,
3.64%) и полное дообучение (253 549 824, 100%). Оба обучены на одном бюджете
(3 эпохи, batch 8, 39 586 пар), оценены жадным декодированием на первых 1500
символах одних и тех же 163 документов.

**Единица анализа — документ.** Средние по жанрам считаются как невзвешенное
среднее пяти жанров: сплит несбалансирован (news — 50 документов,
conversation — 16), и взвешивание по документам отдало бы голос самому
большому жанру. Парные сравнения идут по `doc_id`, а не по средним.""",
    ),
    (
        "code",
        """import difflib
import html
import statistics
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, display
from scipy import stats

from codec import config, metrics
from eval import harness

plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

#: Порядок методов в таблицах: от нижней границы к лучшей модели.
METHODS = ("echo", "ngram", "dictionary", "pilot-lora", "pilot-full")
LABELS = {
    "echo": "echo (скелет)",
    "ngram": "n-грамма",
    "dictionary": "словарь",
    "pilot-lora": "T5-base LoRA",
    "pilot-full": "T5-base full",
}
GENRE_LABELS = {
    "news": "news",
    "fiction": "fiction",
    "conversation": "conversation",
    "social": "social",
    "popular_science": "popular_science",
}

records = harness.read_records(config.RESULTS_DIR / "eval_models.jsonl")
by_doc: dict[str, dict[str, harness.ExampleRecord]] = {}
for record in records:
    by_doc.setdefault(record.doc_id, {})[record.method] = record

rows = []
for doc_id, methods in by_doc.items():
    for method in METHODS:
        record = methods[method]
        rows.append(
            {
                "doc_id": doc_id,
                "genre": record.genre,
                "method": method,
                "cer": record.metrics["cer"],
                "wer": record.metrics["wer"],
                "chrf": record.metrics["chrf"],
                "em_norm": record.metrics["em_norm"],
                # These are recomputed from the texts: the stored records
                # predate the subsequence decomposition.
                "cer_cons": metrics.consonant_error_rate(
                    record.reference, record.hypothesis
                ),
                "cer_vowels": metrics.vowel_error_rate(
                    record.reference, record.hypothesis
                ),
                "cer_other": metrics.nonletter_error_rate(
                    record.reference, record.hypothesis
                ),
                "delta": metrics.length_delta(record.reference, record.hypothesis),
                "loops": metrics.repetition_loops(record.hypothesis),
                "newline": "\\n" in record.hypothesis,
            }
        )

frame = pd.DataFrame(rows)
print(f"записей: {len(records)}, документов: {len(by_doc)}")
display(
    frame.pivot_table(index="method", columns="genre", values="cer", aggfunc="count")
    .reindex(METHODS)
    .rename(index=LABELS)
)""",
    ),
    (
        "markdown",
        """## 1. Качество восстановления

Строки `echo`, n-граммы и словаря — не конкуренты нейросети, а шкала: `echo`
возвращает скелет без восстановления, словарь подставляет самую частую форму,
согласованную со скелетом. `CER (macro)` — среднее по жанрам от среднего CER
внутри жанра, `медиана CER` — по всем 163 документам.

Числа воспроизводят таблицу §3.1 README. Обратите внимание на расхождение
среднего и медианы: у LoRA среднее и медиана почти совпадают (0.129 / 0.121),
у полного дообучения медиана заметно ниже среднего (0.126 / 0.098) — Mean
тянет вверх небольшое число неудачных документов, и именно поэтому средние
двух режимов выглядят почти равными.""",
    ),
    (
        "code",
        """def macro_mean(column: str) -> pd.Series:
    \"\"\"Невзвешенное среднее по жанрам, затем по методам.\"\"\"
    per_genre = frame.groupby(["method", "genre"])[column].mean()
    return per_genre.groupby(level="method").mean().reindex(METHODS)


quality = pd.DataFrame(
    {
        "n": frame.groupby("method").size().reindex(METHODS),
        "CER (macro)": macro_mean("cer"),
        "медиана CER": frame.groupby("method")["cer"].median().reindex(METHODS),
        "chrF": macro_mean("chrf"),
        "WER": macro_mean("wer"),
        "EM (норм.)": macro_mean("em_norm"),
    }
)
quality.index = [LABELS[method] for method in quality.index]
quality.round(3)""",
    ),
    (
        "markdown",
        """### 1.1. По жанрам

Средний CER внутри жанра. Жанровая неоднородность — главная причина, по
которой средние LoRA и full сходятся: LoRA лучше на `conversation`, full — на
`news` и `social`. Колонка «среднее» — macro-среднее пяти жанров.""",
    ),
    (
        "code",
        """per_genre = (
    frame.groupby(["method", "genre"])["cer"]
    .mean()
    .unstack("genre")
    .reindex(METHODS)[list(GENRE_LABELS)]
)
per_genre.columns = [GENRE_LABELS[genre] for genre in per_genre.columns]
per_genre["среднее"] = per_genre.mean(axis=1)
per_genre.index = [LABELS[method] for method in per_genre.index]
per_genre.round(3)""",
    ),
    (
        "markdown",
        """## 2. Парный тест Вилкоксона

Тест сравнивает CER одного и того же документа у двух методов, поэтому
`n = 163` в каждой паре. Поправка Холма применяется ко всем 10 парам пяти
методов. Значимость отвечает только на вопрос «отличие воспроизводится на
этой выборке»; размер эффекта читается по медиане разницы.

**Ключевой контраст.** LoRA против full: медиана ΔCER (LoRA − full) = +0.020
в пользу полного дообучения, W = 1922.0, p < 0.001 (Холм < 0.001). Это
означает, что при равном среднем на типичном документе full точнее, а
совпадение средних — следствие нескольких документов, где LoRA выигрывает
сильнее.

Для жанров с 16–25 документами выводы остаются предварительными независимо
от p: на `conversation` (16 документов) p = 0.056 и после поправки не
значим, поэтому утверждение «LoRA лучше на диалогах» снимается.""",
    ),
    (
        "code",
        """def holm(p_values: list[float]) -> list[float]:
    \"\"\"Holm step-down: monotone, capped at 1, NaN-safe.\"\"\"
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (len(p_values) - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def p_label(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


wide = frame.pivot(index="doc_id", columns="method", values="cer")

rows = []
for left, right in combinations(METHODS, 2):
    paired = wide[[left, right]].dropna()
    statistic, p_value = stats.wilcoxon(paired[left], paired[right])
    rows.append(
        {
            "A": left,
            "B": right,
            "медиана ΔCER": float((paired[left] - paired[right]).median()),
            "W": float(statistic),
            "p": float(p_value),
        }
    )
pairwise = pd.DataFrame(rows)
pairwise["p Holm"] = holm(pairwise["p"].tolist())
pairwise["p"] = pairwise["p"].map(p_label)
pairwise["p Holm"] = pairwise["p Holm"].map(p_label)
pairwise["медиана ΔCER"] = pairwise["медиана ΔCER"].round(3)
pairwise[["A", "B"]] = pairwise[["A", "B"]].replace(LABELS)
pairwise.round({"W": 1})""",
    ),
    (
        "code",
        """lora = wide["pilot-lora"]
full = wide["pilot-full"]
statistic, p_value = stats.wilcoxon(lora, full)
delta = lora - full

print(f"W = {statistic:.1f}, p = {p_value:.2e}")
print(f"медиана ΔCER (LoRA − full) = {delta.median():+.3f}")
print(f"средняя ΔCER = {delta.mean():+.3f}")
print(
    f"документов лучше у LoRA: {(delta < 0).sum()}, "
    f"у full: {(delta > 0).sum()}, ничья: {(delta == 0).sum()}"
)

genre_rows = []
for genre, subset in frame.groupby("genre"):
    paired = subset.pivot(index="doc_id", columns="method", values="cer")
    _, genre_p = stats.wilcoxon(paired["pilot-lora"], paired["pilot-full"])
    genre_rows.append(
        {
            "жанр": GENRE_LABELS[genre],
            "n": len(paired),
            "LoRA": paired["pilot-lora"].mean(),
            "full": paired["pilot-full"].mean(),
            "медиана ΔCER": (paired["pilot-lora"] - paired["pilot-full"]).median(),
            "p": genre_p,
        }
    )
genre_table = pd.DataFrame(genre_rows)
genre_table["p Holm"] = holm(genre_table["p"].tolist())
genre_table["p"] = genre_table["p"].map(p_label)
genre_table["p Holm"] = genre_table["p Holm"].map(p_label)
genre_table.round({"LoRA": 3, "full": 3, "медиана ΔCER": 3})""",
    ),
    (
        "markdown",
        """## 3. Цена адаптации: обучаемые параметры против CER

Ось X — число обучаемых параметров, логарифмическая шкала (symlog, чтобы
показать методы без обучения). У `echo`, n-граммы и словаря обучаемых
параметров нет, поэтому они стоят на левом краю: их качество куплено не
обучением, а эвристикой.

Точка LoRA почти не отличается от full по среднему CER, но выигрывает по
цене: 3.64% параметров. Это и есть ответ на исследовательский вопрос в
терминах среднего качества; парный тест показывает, что ценой этого выигрыша
является медианная точность.""",
    ),
    (
        "code",
        """config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

params = pd.Series(
    {
        "echo": 0,
        "ngram": 0,
        "dictionary": 0,
        "pilot-lora": config.LORA_PARAMS,
        "pilot-full": config.BASE_PARAMS,
    }
)

fig, axis = plt.subplots(figsize=(6.4, 3.6))
for method in METHODS:
    axis.scatter(
        max(params[method], 0),
        quality.loc[LABELS[method], "CER (macro)"],
        s=46,
        label=LABELS[method],
    )
    axis.annotate(
        LABELS[method],
        (max(params[method], 0), quality.loc[LABELS[method], "CER (macro)"]),
        textcoords="offset points",
        xytext=(6, 5),
        fontsize=8,
    )
axis.set_xscale("symlog", linthresh=1e5)
axis.set_xlabel("обучаемые параметры")
axis.set_ylabel("CER (macro)")
axis.set_title("L1, 163 документа × 1500 символов")
axis.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(config.FIGURES_DIR / "params_vs_cer.png", bbox_inches="tight")
plt.show()""",
    ),
    (
        "markdown",
        """## 4. Размер артефакта

LoRA сохраняет только адаптер, full fine-tuning — полную копию весов. Размеры
ниже прочитаны из файлов (`Path.stat()`), а не вписаны в текст: fp32-адаптер
весит 35.3 МиБ, полная копия — 932 МиБ. В bf16 те же артефакты были бы вдвое
меньше, но опубликованные чекпоинты сохранены в fp32.

Мультитенантный сценарий: одна базовая модель и пять жанровых адаптеров
против пяти полных копий. Выигрыш по диску — около 4.2×, и он не зависит от
точности хранения.""",
    ),
    (
        "code",
        """adapter = config.CHECKPOINTS_DIR / "pilot-lora" / "adapter_model.safetensors"
full_weights = config.CHECKPOINTS_DIR / "pilot-full" / "model.safetensors"

if adapter.exists() and full_weights.exists():
    sizes = pd.DataFrame(
        [
            {"артефакт": "LoRA-адаптер", "байт": adapter.stat().st_size},
            {"артефакт": "полные веса", "байт": full_weights.stat().st_size},
        ]
    )
    sizes["МиБ"] = (sizes["байт"] / 2**20).round(1)
    display(sizes.set_index("артефакт"))

    base = full_weights.stat().st_size
    lora_one = adapter.stat().st_size
    multi_lora = base + 5 * lora_one
    multi_full = 5 * base
    print(
        f"5 жанров: одна база + 5 адаптеров = {multi_lora / 2**20:.0f} МиБ, "
        f"5 полных копий = {multi_full / 2**20:.0f} МиБ, "
        f"выигрыш {multi_full / multi_lora:.1f}×"
    )

    fig, axis = plt.subplots(figsize=(4.6, 3.0))
    axis.bar(["LoRA", "full"], [lora_one / 2**20, base / 2**20], color=["#4c72b0", "#dd8452"])
    axis.set_ylabel("МиБ")
    axis.set_title("Размер артефакта специализации")
    for index, value in enumerate([lora_one / 2**20, base / 2**20]):
        axis.text(index, value, f"{value:.0f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "artifact_size.png", bbox_inches="tight")
    plt.show()
else:
    print("чекпоинты не найдены: таблица размеров пропущена")""",
    ),
    (
        "markdown",
        """## 5. Таксономия ошибок

Три CER ниже считаются на непересекающихся подпоследовательностях:
согласные, гласные и не-буквы (пробелы, пунктуация, цифры). Это не доли
одной ошибки, а три независимых взгляда: T5 может потерять пробел, хотя все
согласные скопирует. Разложить ошибку по выравниванию всего текста нельзя —
Левенштейн сопоставляет символы через границы слов и находит «замены
согласных» там, где слово лишь заново огласовано.

`cer_cons` у `echo`, n-граммы и словаря равен нулю по построению: они берут
согласные прямо из скелета. У T5 он не нулевой — это ошибка копирования, а
не потерянная информация. Вторая таблица — слова: дословно скопировано,
отличается только гласными/регистром, изменены согласные. Именно она даёт
цифры §3.3 README: 9.3% и 7.0%.""",
    ),
    (
        "code",
        """error_table = pd.DataFrame(
    {
        "CER": macro_mean("cer"),
        "согласные": macro_mean("cer_cons"),
        "гласные": macro_mean("cer_vowels"),
        "не-буквы": macro_mean("cer_other"),
    }
)
error_table.index = [LABELS[method] for method in error_table.index]
display(error_table.round(3))

word_rows = []
for method in METHODS:
    counts: Counter = Counter()
    for doc_id in wide.index:
        record = by_doc[doc_id][method]
        counts.update(metrics.word_alignment(record.reference, record.hypothesis))
    total = max(counts["words"], 1)
    word_rows.append(
        {
            "метод": LABELS[method],
            "слов": counts["words"],
            "дословно": counts["verbatim"] / total,
            "только гласные/регистр": counts["vowel_case"] / total,
            "изменены согласные": counts["consonant"] / total,
            "пропущено": counts["missing"] / total,
        }
    )
word_table = pd.DataFrame(word_rows).set_index("метод")
word_table.round(3)""",
    ),
    (
        "markdown",
        """## 6. Дегенерация декодирования

`Δ длины` — среднее относительное изменение длины (гипотеза − эталон) в
долях эталона; `обрыв <−5%` и `>5%` — сколько документов сжалось или выросло
больше чем на 5% (ранний EOS и петли соответственно); `циклы` — сколько
гипотез содержат фрагмент в 80 символов, повторённый не менее трёх раз;
`переводы строк` — в скольких гипотезах сохранился `\\n`.

Последняя колонка — не дефект модели, а налог токенизатора: SentencePiece
нормализует `\\n` в пробел, поэтому ни один T5-чекпоинт не выдаёт ни одного
перевода строки, тогда как `echo` и бейзлайны сохраняют все. Это постоянная
добавка к CER всех T5-моделей, и читать её как ошибку восстановления нельзя.""",
    ),
    (
        "code",
        """degeneration = pd.DataFrame(
    {
        "Δ длины, среднее": frame.groupby("method")["delta"].mean(),
        "обрыв <−5%": frame.groupby("method")["delta"].apply(lambda values: (values < -0.05).sum()),
        ">5%": frame.groupby("method")["delta"].apply(lambda values: (values > 0.05).sum()),
        "циклы": frame.groupby("method")["loops"].sum(),
        "переводы строк": frame.groupby("method")["newline"].sum(),
    }
).reindex(METHODS)
degeneration.index = [LABELS[method] for method in degeneration.index]
degeneration""",
    ),
    (
        "markdown",
        """## 7. Качественный разбор

Для каждого режима — лучший (минимум CER), медианный и худший документ.
Фрагмент начинается за 120 символов до первого расхождения с эталоном и
обрезан до 400 символов. Это иллюстрация, а не результат: один документ
ничего не доказывает, он показывает характер ошибок — лексический дрейф у
LoRA (похожие по форме слова, сохранённый синтаксис) и петли у full
fine-tuning на диалогах.""",
    ),
    (
        "code",
        """def fragment(reference: str, hypothesis: str, context: int = 120, width: int = 400):
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    start = 0
    for tag, i1, _i2, _j1, _j2 in matcher.get_opcodes():
        if tag != "equal":
            start = max(0, i1 - context)
            break
    end = min(len(reference), start + width)
    return reference[start:end], hypothesis[start:end]


def show_example(method: str, doc_id: str) -> None:
    record = by_doc[doc_id][method]
    reference, hypothesis = fragment(record.reference, record.hypothesis)
    header = (
        f"<b>{LABELS[method]}</b> · {record.genre} · {doc_id} · "
        f"CER {record.metrics['cer']:.3f} · "
        f"{len(record.hypothesis) - len(record.reference):+d} символов"
    )
    body = (
        f"<pre style='white-space:pre-wrap;margin:0 0 10px'>"
        f"<span style='color:#555'>эталон:</span>\\n{html.escape(reference)}\\n\\n"
        f"<span style='color:#555'>гипотеза:</span>\\n{html.escape(hypothesis)}</pre>"
    )
    display(HTML(header + body))


for method in ("pilot-lora", "pilot-full"):
    ordered = (
        frame[frame["method"] == method]
        .sort_values("cer")[["doc_id", "cer"]]
        .reset_index(drop=True)
    )
    picks = {
        "лучший": ordered.iloc[0],
        "медианный": ordered.iloc[len(ordered) // 2],
        "худший": ordered.iloc[-1],
    }
    for title, row in picks.items():
        display(HTML(f"<h4>{title} документ</h4>"))
        show_example(method, row["doc_id"])""",
    ),
    (
        "markdown",
        """## 8. Выводы и ограничения

**Что показано.** LoRA с 3.64% обучаемых параметров воспроизводит среднее
качество полного дообучения (CER 0.129 против 0.126), но уступает на типичном
документе: медиана ΔCER +0.020, W = 1922.0, p < 0.001, 130 документов лучше
у full против 25 у LoRA. Преимущество full на `news` и `social` значимо;
преимущество LoRA на `conversation` по среднему (0.121 против 0.152) на
парных данных исчезает (p = 0.056, после поправки Холма внутри пяти жанров —
0.078).

**Что важно не перепутать.**

1. **Среднее и медиана расходятся.** Средние двух режимов почти равны, но
   full выдаёт больше катастрофических документов (петли на диалогах), и
   именно они тянут среднее вверх. Судить по одной колонке нельзя.
2. **Словарный бейзлайн сильнее, чем кажется.** На сбалансированной выборке
   5 МБ он даёт CER 0.131 — практически столько же, сколько LoRA. Выигрыш
   нейросети виден на chrF (0.757 против 0.678) и WER, но не на macro-CER.
   Это ограничение постановки: L1 удаляет только гласные, и словарь
   восстанавливает большинство частотных слов.
3. **Один seed.** Разброс между запусками не оценён; медианный разрыв
   +0.020 стабилен по 163 документам, но не по сидам.
4. **1500 символов.** Оценка идёт на префиксе документа; на полных текстах
   статистика обрывов и петель была бы другой.
5. **Налог токенизатора.** T5 не может выдать `\\n` (см. §6), это постоянная
   добавка к CER, а не ошибка восстановления.
6. **3 эпохи.** Это не потолок качества: в родительском исследовании базовая
   модель на 10 эпохах доходит до CER 0.071. Здесь сравниваются режимы на
   равном бюджете, а не достигается лучший результат.

Числа и таблицы выше пересчитываются из `eval/results/eval_models.jsonl`
командой `python scripts/build_notebook.py`; тесты
`tests/test_reproduce.py` проверяют те же значения.""",
    ),
    (
        "code",
        """plt.close("all")""",
    ),
]


def build() -> Path:
    config.NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}

    for index, (kind, source) in enumerate(CELLS):
        cell = (
            nbformat.v4.new_markdown_cell(source)
            if kind == "markdown"
            else nbformat.v4.new_code_cell(source)
        )
        cell["id"] = f"cell-{index:02d}"
        notebook.cells.append(cell)

    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.validate(notebook)
    notebook.cells[-1].outputs = []
    nbformat.write(notebook, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"written: {path}")
