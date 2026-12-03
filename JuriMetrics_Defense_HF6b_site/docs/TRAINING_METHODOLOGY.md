# Методологія навчання власного encoder

## Дані та розділення

Реальні записи повинні мати перевірене джерело ЄДРСР, явний `facts`,
`human_reviewed=true`, `kind=real`. Пара повинна мати двох різних учасників,
бінарний label, справжнього `annotated_by` і `human_reviewed=true`.
Прапорці не замінюють юридичну експертну перевірку. Програма не створює
позитивні/негативні human labels та не навчається на результатах рішень.

Перед поділом експерт об'єднує пов'язані рішення за `case_group`.
Потрібно щонайменше 12 незалежних груп (6 лише для synthetic smoke).
Відтворюване shuffle(seed=42), приблизно 60/20/20 за групами.
Міжгрупові пари, учасники яких потрапили в різні partition, виключаються й
підраховуються. У кожному partition потрібні обидва класи.
Ідентичні нормалізовані описи в різних partition блокують навчання.
Словник і BM25 статистика будуються лише на training частині.

## Оптимізація

`L = BCEWithLogits(pair_logit,y) + 0.3 Lcontrastive`;
`Lcontrastive = mean[y(1-cos(za,zb))² + (1-y)max(cos(za,zb)-0.2,0)²]`.
Використано AdamW(lr=0.002, weight_decay=0.001), batch 16,
gradient clipping norm 1, seed Python/PyTorch і deterministic algorithms.
Цільовий пристрій CPU; `trainer.train(...,device='cuda')` дозволений лише
коли CUDA справді доступна. Відтворюваність між різними версіями PyTorch,
CUDA й обладнанням не гарантується.

Validation BCE керує early stopping (patience=6), зберігається найкращий
стан. Історія містить training loss і validation BCE кожної епохи:
їх розходження дозволяє побачити overfitting. Поріг класифікації кожного
методу вибирається на validation F1; test не використовується для
словника, оптимізації, early stopping або підбору порогів.

Порівнюються keyword Jaccard, BM25, neural pair head, hybrid.
Обчислюються pair F1/precision/recall/confusion matrix, Brier/ECE та bins,
Precision@K, Recall@K, MRR, nDCG@K. Retrieval метрики стосуються тільки
розмічених кандидатів, не повного нерозміченого реєстру. Latency виміряна
для всіх методів разом, Python peak memory не враховує native tensor
allocator. За наявності psutil додатково вимірюється whole-process RSS до
і після evaluation; це не native peak. Це явні обмеження експерименту.

Звіт зафіксований у checkpoint. Якщо neural F1 або hybrid nDCG гірші за
BM25, inference eligibility=false, активним залишається lexical.
Автоматичний поріг у 20 test пар лише мінімальний запобіжник; цього
недостатньо для широкого висновку про точність на судовій практиці України.
Для наступної наукової публікації після зміни моделі потрібен новий
зовнішній holdout, а не багаторазове налаштування на старому test.

## Команди

```console
python manage.py ai_prepare_dataset --help
python manage.py ai_train_custom --help
python manage.py ai_evaluate_custom --help
python manage.py ai_status
```

У командах передайте файли cases/pairs та приватну директорію виводу
згідно з `--help`. API Python:

```python
from jurimetrics_ai.custom_engine.dataset import prepare_dataset
from jurimetrics_ai.custom_engine.trainer import train
from jurimetrics_ai.custom_engine.evaluator import evaluate_checkpoint
prepare_dataset("cases.jsonl", "pairs.jsonl", "private/prepared", seed=42)
report = train("cases.jsonl", "pairs.jsonl", "private/models", epochs=40, seed=42)
evaluation = evaluate_checkpoint(report["checkpoint_path"], "cases.jsonl", "pairs.jsonl")
```

`allow_synthetic=True` існує виключно для механічних smoke tests;
такий checkpoint ніколи не активується для реального пошуку.
