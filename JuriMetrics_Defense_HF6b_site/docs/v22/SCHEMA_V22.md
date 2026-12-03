# Схема бази корпусу JuriMetrics 22.0 (`corpus_v22.sqlite3`, схема 3)

Файл лежить у профілі користувача поруч зі старою базою `autonomous_ai.sqlite3` (яка не змінюється). Режим WAL,
короткоживучі з'єднання, запис серіалізовано блокуванням процесу. Відсутні значення — `NULL`.

## Рівні походження (ніколи не підмінюються)

| `decisions.data_level` | Значення |
|---|---|
| `official_metadata` | рядок офіційних відкритих даних ЄДРСР (файл, SHA-256, чи завантажено програмою — у `import_jobs.options`) |
| `manual` | документ, доданий користувачем (приватний для акаунта, якщо `owner_id` заданий) |
| `legacy` | перенесено з бази v20/v21 (походження програмою не підтверджене) |
| `synthetic` | синтетичні контрольні дані (маркер `SYNTHETIC_TEST_DATA` в архіві) — за замовчуванням виключені з пошуку й статистики |

| `decisions.text_level` | Значення |
|---|---|
| `none` | тексту немає |
| `official_text` | текст отримано програмою з `doc_url` офіційного сервера (URL, час, тип вмісту — у `source_documents.provenance`) |
| `user_text` | текст із файлу користувача (ID узято з назви файлу; походження не підтверджене) |
| `manual` / `legacy` / `synthetic` | відповідно |

Ознаки: `verified = 'auto'` — визначено правилами; `expert_confirmed` / `expert_corrected` — людиною (автоматичне значення
зберігається поряд: `outcomes.auto_code`, `fact_states.auto_status`).

## Таблиці

| Таблиця | Призначення | Ключові поля |
|---|---|---|
| `courts` | суди | `court_code` (UNIQUE), `name`, `instance_code`, `region_code`, `source` |
| `case_categories` | категорії справ (довідник `cause_categories`) | `category_code`, `name` |
| `dictionaries` | усі довідники архіву без змін | `(kind, code)`, `name`, `extra` |
| `cases` | судові справи | `cause_num_norm` (UNIQUE), `cause_num` |
| `decisions` | окремі рішення | `doc_id` (UNIQUE, справжній ID ЄДРСР або `manual:…`), `case_id`, `court_id`, `judgment_code`, `justice_kind_code`, `category_code`, `category` (модуль), `category_basis`, `instance`, `cause_num`, `adjudication_date`, `receipt_date`, `date_publ`, `judge`, `doc_url`, `reg_status` (active/removed), `data_level`, `text_level`, `has_text`, `row_checksum`, `raw_meta` (zlib-JSON первинного рядка), `version`, `pipeline_*`, `verification`, `owner_id` |
| `decision_versions` | попередні версії змінених записів | `decision_id`, `version`, `row_checksum`, `raw_meta`, `replaced_at`, `job_id` |
| `source_documents` | первинні документи без змін | `content` (zlib оригінальних байтів), `sha256`, `size`, `encoding`, `mime`, `origin`, `provenance`, `text` (витягнутий) |
| `decision_sections` | межі частин документа | `section` (header/facts/positions/reasoning/dispositive), `start`, `end_` |
| `legal_norms` | норми | `(code, article, part, point)` UNIQUE |
| `legal_norm_versions` | редакції норм (задає дослідник) | `norm_id`, `valid_from`, `valid_to`, `label`, `source` |
| `decision_norms` | норми рішення | `role` (primary/mentioned), `mentions`, `quote`, `section` |
| `factual_assertions` | твердження | `proposition`, `subject`, `action`, `object`, `negated`, `source`, `source_role`, `procedural_role`, `kind`, `modality`, `temporal`, `legal_significance`, `proof_status`, `quote`, `start`, `end_`, `confidence`, `via` |
| `fact_states` | підсумковий стан положення в рішенні | `status` (7 станів), `positive_sources`, `negative_sources`, `court_finding`, `evidence_sufficiency`, `supporting_evidence`, `auto_status` |
| `evidence_items` | докази | `evidence_type`, `state` (present/absent/examined/not_examined/rejected/mentioned) |
| `proceedings` | процесуальні події | `event_type`, `event_date`, `quote` |
| `parties` | процесуальні ролі | `role`, `mention` |
| `outcomes` | результат | `category`, `code`, `label`, `group_code`, `final`, `details` (вид і міра покарання, сума…), `quote`, `confidence`, `basis`, `verified`, `auto_code` |
| `extracted_features` | табличні ознаки (позиції сторін, мотивування, причини результату …) | `feature`, `value`, `method`, `confidence` |
| `verification_records` | журнал ручних перевірок | `target`, `field`, `old_value`, `new_value`, `verdict`, `user_id` |
| `embeddings` | векторні представлення | `model` (у v22: `tf-reasoning` — TF основ слів, не нейромережа) |
| `research_projects`, `analysis_results`, `analyst_history` | дослідження й історія — **`owner_id` обов'язковий** | |
| `similarity_pairs`, `expert_labels`, `dataset_versions`, `model_versions` | розмітка, версії датасетів і ваг | `owner_id`, `synthetic` |
| `import_jobs`, `import_errors` | задачі імпорту (відновлення з `member` + `next_record`) і журнал | |
| `audit_logs` | журнал операцій | `action`, `target`, `details`, `user_id` |
| `decisions_fts` (+ `_vocab`) | FTS5 основ слів текстів (contentless_delete; на старому SQLite — звичайна FTS5) | |

## Міграції

`schema_meta.schema_version` + `schema_migrations`. Перед оновленням непорожньої бази — `verified_backup` (копія через
SQLite backup API, перевірка `integrity_check`, маніфест SHA-256). Нова база створюється одразу в актуальній схемі.
Новіша схема, ніж знає програма, → відмова відкривати (захист від пошкодження старою версією).

## Відновлення без перейменування відкритого файлу (WinError 32)

`CorpusDB.restore(backup)`: копія перевіряється, поточний стан зберігається окремою копією, далі сторінки копії
записуються в **той самий файл** через `sqlite3.Connection.backup` — без `rename/replace/unlink` файлу бази.
Тест `test_m21` перехоплює будь-яку спробу перейменувати чи видалити файл бази під час копіювання й відновлення.

## Схема 4 (JuriMetrics 22.1.0)
Міграція 3 → 4 лише додає таблиці й подання (після перевіреної резервної копії); наявні дані не змінюються.

| Об'єкт | Тип | Призначення |
|---|---|---|
| `legal_categories` | таблиця | 5 модулів категорій: назва, маркери виду судочинства, кодекси, системи результатів, специфічні поля |
| `norm_category_map` | таблиця | зіставлення «норма → category_code ЄДРСР» з назв довідника архіву; `confirmed`: 0 авто, 1 підтверджено, −1 відхилено |
| `field_provenance` | таблиця | ручні винятки походження окремих полів (пріоритет над автоматичним) |
| `research_results` | таблиця | журнал досліджень: запит, воронка етапів, кількість точних / потенційних / несумісних, статистика, аналіз опису |
| `decision_status_flags` | подання | неексклюзивні статуси VERIFIED_SOURCE, METADATA_ONLY, FULL_TEXT_AVAILABLE, AUTO_EXTRACTED, HUMAN_REVIEWED, SYNTHETIC |
| `decision_field_provenance` | подання | походження реквізитів / категорії / тексту / результату / фактів / норм (official_metadata, full_text, auto_classification, human_review, …) |
| `search_index_status` | подання | стан обробки й індексації кожного рішення (FTS, кількість норм, фактів, доказів) |
| `extracted_facts` | подання | факти зі статусами доведеності (над `fact_states`) |
| `research_admin_offence`, `research_criminal`, `research_civil`, `research_commercial`, `research_administrative` | подання | дослідницькі таблиці за категоріями з категорійними полями |

Номер справи (`cases.cause_num_norm`) і ID рішення (`decisions.doc_id`) зберігаються окремо; одна справа може мати кілька рішень.
