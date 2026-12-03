from decimal import Decimal
from pathlib import Path

from django import forms
from django.conf import settings
from django.core.validators import URLValidator


class DecisionSearchForm(forms.Form):
    mode = forms.ChoiceField(required=False, initial="description", widget=forms.HiddenInput,
        choices=(("description", "Описати ситуацію"), ("features", "Пошук за ознаками"), ("number", "Номер справи")))
    event = forms.ChoiceField(label="Тип обставин", required=False, choices=(("", "Усі типи"),
        ("fraud", "Шахрайство / обман"), ("collision", "ДТП / наїзд"), ("refusal", "Відмова від огляду"),
        ("theft", "Крадіжка"), ("bribery", "Неправомірна вигода"), ("drugs", "Наркотики"), ("injury", "Тілесні ушкодження"), ("intox", "Сп’яніння")))
    evidence_type = forms.ChoiceField(label="Докази, згадані в тексті", required=False,
        choices=(("", "Не обмежувати"), ("protocol", "Протокол"), ("video", "Відеозапис"), ("witness", "Свідок")))
    procedural = forms.ChoiceField(label="Процесуальна обставина", required=False,
        choices=(("", "Не обмежувати"), ("absence", "Неявка до суду"), ("hearing", "Судовий розгляд / засідання")))
    review_refusal = forms.ChoiceField(label="Відмова від огляду — уточнення користувача", required=False,
        choices=(("", "Автоматично / невідомо"), ("yes", "Підтверджую відмову"), ("no", "Заперечую відмову")),
        help_text="Уточнення лише для цього пошуку; текст документа не змінюється.")
    verification = forms.ChoiceField(label="Статус перевірки", required=False,
        choices=(("", "Усі з попередженнями"), ("verified", "Лише перевірені рішення")))
    q = forms.CharField(
        label="Опишіть справу звичайним текстом",
        required=False,
        max_length=2000,
        widget=forms.Textarea(
            attrs={
                "rows": 4,
                "placeholder": (
                    "Наприклад: стаття 130 КУпАП, водій відмовився від огляду "
                    "на стан сп'яніння"
                ),
            }
        ),
    )
    case_number = forms.CharField(label="Номер справи", required=False, max_length=120)
    article = forms.CharField(label="Стаття", required=False, max_length=100)
    article_part = forms.CharField(label="Частина статті", required=False, max_length=80)
    court = forms.CharField(label="Суд", required=False, max_length=255)
    judge = forms.CharField(label="Суддя", required=False, max_length=255)
    category = forms.CharField(label="Категорія", required=False, max_length=160)
    outcome = forms.CharField(label="Результат", required=False, max_length=255)
    date_from = forms.DateField(
        label="Дата від", required=False, widget=forms.DateInput(attrs={"type": "date"})
    )
    date_to = forms.DateField(
        label="Дата до", required=False, widget=forms.DateInput(attrs={"type": "date"})
    )
    sort = forms.ChoiceField(
        label="Сортування",
        required=False,
        choices=(
            ("", "Найновіші"),
            ("oldest", "Найстаріші"),
            ("case_number", "Номер справи"),
        ),
    )

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get("date_from")
        date_to = cleaned_data.get("date_to")
        if date_from and date_to and date_from > date_to:
            self.add_error("date_to", "Кінцева дата має бути не раніше початкової.")
        return cleaned_data


class AnalysisForm(forms.Form):
    narrative = forms.CharField(
        label="Опишіть ситуацію своїми словами",
        required=False,
        max_length=2400,
        widget=forms.Textarea(attrs={
            "rows": 5,
            "placeholder": "Наприклад: чувіха збила чувіху, і їй дали 3 роки. Можна писати українською, російською чи розмовною мовою.",
            "class": "v81-natural-input",
        }),
    )
    result_hint = forms.CharField(
        label="Відомий результат / покарання (необов’язково)",
        required=False, max_length=255,
        widget=forms.TextInput(attrs={"placeholder": "Наприклад: 3 роки позбавлення волі"}),
    )
    ranking_mode = forms.ChoiceField(
        label="Режим ранжування",
        required=False,
        choices=(
            ("facts", "За обставинами (для юридичного порівняння)"),
            ("facts_outcome", "За обставинами + відомим результатом"),
        ),
        initial="facts",
        help_text="Результат не доводить зіставність фактичних обставин.",
    )
    verification_filter = forms.ChoiceField(
        label="Джерела",
        required=False,
        choices=(("all", "Усі кандидати з попередженнями"),
                 ("verified", "Тільки підтверджені основні рішення")),
        initial="all",
    )
    result_limit = forms.TypedChoiceField(
        label="Показати записів із кожного корпусу",
        required=False,
        choices=((10,"10"),(20,"20"),(40,"40")),
        coerce=int, initial=20,
    )
    article = forms.CharField(label="Стаття (якщо відома)", required=False, max_length=100)
    article_part = forms.CharField(label="Частина статті", required=False, max_length=80)
    date_from = forms.DateField(
        label="Дата рішення від", required=False, widget=forms.DateInput(attrs={"type": "date"})
    )
    date_to = forms.DateField(
        label="Дата рішення до", required=False, widget=forms.DateInput(attrs={"type": "date"})
    )
    similarity_threshold = forms.DecimalField(
        label="Поріг подібності (тільки Java-аналіз)",
        help_text="Для пошуку кандидатів поріг не застосовується. Він використовується тільки під час порівняння відібраних рішень у Java.",
        min_value=Decimal("0.0"),
        max_value=Decimal("1.0"),
        initial=Decimal("0.80"),
        max_digits=3,
        decimal_places=2,
    )

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get("date_from")
        date_to = cleaned_data.get("date_to")
        if date_from and date_to and date_from > date_to:
            self.add_error("date_to", "Кінцева дата має бути не раніше початкової.")
        return cleaned_data


class DecisionImportForm(forms.Form):
    source_name = forms.CharField(label="Назва джерела", max_length=200)
    source_url = forms.URLField(
        label="URL джерела",
        required=False,
        max_length=1000,
        validators=[URLValidator(schemes=("http", "https"))],
    )
    dataset_version = forms.CharField(label="Версія набору", required=False, max_length=120)
    is_synthetic = forms.BooleanField(
        label="Це синтетичні демонстраційні дані", required=False
    )
    file = forms.FileField(label="Файл CSV, TSV, JSON, JSONL, TXT, PDF або ZIP")

    def clean_file(self):
        uploaded_file = self.cleaned_data["file"]
        if uploaded_file.size > settings.IMPORT_MAX_BYTES:
            raise forms.ValidationError(
                f"Розмір файлу перевищує ліміт {settings.IMPORT_MAX_BYTES // (1024 * 1024)} МБ."
            )
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix not in {".csv", ".tsv", ".json", ".jsonl", ".txt", ".pdf", ".zip"}:
            raise forms.ValidationError("Підтримуються .csv, .tsv, .json, .jsonl, .txt, .pdf та .zip.")
        return uploaded_file


class DecisionTextPreviewForm(forms.Form):
    text = forms.CharField(
        label="Текст судового рішення",
        max_length=250_000,
        strip=False,
        widget=forms.Textarea(
            attrs={
                "rows": 16,
                "placeholder": "Вставте текст рішення. Він не буде збережений до підтвердження.",
            }
        ),
    )


class DecisionTextSaveForm(forms.Form):
    text = forms.CharField(
        widget=forms.HiddenInput, max_length=250_000, strip=False
    )
    source_name = forms.CharField(label="Назва джерела / набору", max_length=200)
    is_synthetic = forms.BooleanField(
        label="Це синтетичний демонстраційний текст", required=False
    )
    source_url = forms.URLField(
        label="Посилання на першоджерело конкретного рішення",
        required=False,
        max_length=1000,
        validators=[URLValidator(schemes=("http", "https"))],
    )
    source_identifier = forms.CharField(
        label="Ідентифікатор рішення в джерелі", required=False, max_length=160
    )
    case_number = forms.CharField(label="Номер справи", max_length=120)
    article = forms.CharField(label="Стаття", max_length=100)
    article_part = forms.CharField(label="Частина статті", required=False, max_length=80)
    decision_date = forms.DateField(
        label="Дата рішення",
        required=False,
        input_formats=("%Y-%m-%d",),
        widget=forms.DateInput(attrs={"type": "date"}),
    )
    court_name = forms.CharField(label="Суд", required=False, max_length=255)
    judge_name = forms.CharField(label="Суддя", required=False, max_length=255)
    category = forms.CharField(label="Категорія", required=False, max_length=160)
    procedural_context = forms.CharField(
        label="Процесуальний контекст", required=False, max_length=255
    )
    circumstances = forms.CharField(
        label="Обставини", required=False, widget=forms.Textarea(attrs={"rows": 4})
    )
    outcome = forms.CharField(label="Результат", required=False, max_length=255)
