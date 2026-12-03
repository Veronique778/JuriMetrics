from django import forms
from decimal import Decimal, InvalidOperation

from analysis.models import DiscrepancyReview, ResearchProject


class ResearchProjectForm(forms.ModelForm):
    class Meta:
        model = ResearchProject
        fields = (
            "title",
            "description",
            "research_question",
            "legal_topic",
            "article",
            "date_from",
            "date_to",
            "courts",
            "factual_criteria",
            "procedural_criteria",
            "inclusion_rules",
            "exclusion_rules",
            "similarity_threshold",
            "outcome_categories",
            "notes_and_findings",
        )
        widgets = {
            "description": forms.Textarea(attrs={"rows": 3}),
            "research_question": forms.Textarea(attrs={"rows": 3}),
            "date_from": forms.DateInput(attrs={"type": "date"}),
            "date_to": forms.DateInput(attrs={"type": "date"}),
            "courts": forms.Textarea(attrs={"rows": 2}),
            "factual_criteria": forms.Textarea(attrs={"rows": 3}),
            "procedural_criteria": forms.Textarea(attrs={"rows": 3}),
            "inclusion_rules": forms.Textarea(attrs={"rows": 3}),
            "exclusion_rules": forms.Textarea(attrs={"rows": 3}),
            "outcome_categories": forms.Textarea(attrs={"rows": 2}),
            "notes_and_findings": forms.Textarea(attrs={"rows": 4}),
        }

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get("date_from")
        date_to = cleaned_data.get("date_to")
        if date_from and date_to and date_from > date_to:
            self.add_error("date_to", "Кінцева дата має бути не раніше початкової.")
        return cleaned_data


class SensitivityForm(forms.Form):
    thresholds = forms.CharField(
        label="Пороги подібності",
        initial="0.60, 0.70, 0.80, 0.90",
        help_text="Вкажіть від 2 до 5 різних значень від 0 до 1 через кому.",
        widget=forms.TextInput(attrs={"placeholder": "0.60, 0.70, 0.80, 0.90"}),
    )

    def clean_thresholds(self):
        raw_values = self.cleaned_data["thresholds"].split(",")
        if not 2 <= len(raw_values) <= 5:
            raise forms.ValidationError("Потрібно вказати від двох до п'яти порогів.")
        try:
            values = [Decimal(value.strip()) for value in raw_values]
        except (InvalidOperation, ValueError) as exc:
            raise forms.ValidationError("Кожен поріг має бути числом від 0 до 1.") from exc
        if any(not Decimal("0") <= value <= Decimal("1") for value in values):
            raise forms.ValidationError("Кожен поріг має бути числом від 0 до 1.")
        if len(set(values)) != len(values):
            raise forms.ValidationError("Пороги мають бути унікальними.")
        return values


class HypothesisForm(forms.Form):
    title = forms.CharField(label="Назва гіпотези", max_length=200)
    research_question = forms.CharField(
        label="Дослідницьке питання",
        widget=forms.Textarea(attrs={"rows": 3}),
    )
    legal_topic = forms.CharField(label="Правова тема", max_length=200, required=False)
    article = forms.CharField(label="Стаття / норма", max_length=120, required=False)
    comparison_group = forms.CharField(
        label="Група порівняння",
        max_length=200,
        required=False,
        help_text="Наприклад: 2022 vs 2024 або суди X та Y.",
    )
    inclusion_criteria = forms.CharField(
        label="Критерії включення",
        widget=forms.Textarea(attrs={"rows": 3}),
        required=False,
    )
    exclusion_criteria = forms.CharField(
        label="Критерії виключення",
        widget=forms.Textarea(attrs={"rows": 3}),
        required=False,
    )
    outcome_variable = forms.CharField(
        label="Змінна результату",
        max_length=200,
        required=False,
    )
    explanatory_variables = forms.CharField(
        label="Пояснювальні змінні",
        widget=forms.Textarea(attrs={"rows": 3}),
        required=False,
    )
    date_from = forms.DateField(label="Дата від", required=False, widget=forms.DateInput(attrs={"type": "date"}))
    date_to = forms.DateField(label="Дата до", required=False, widget=forms.DateInput(attrs={"type": "date"}))
    minimum_sample_size = forms.IntegerField(label="Мінімальний обсяг вибірки", min_value=1, initial=20)
    analysis_method = forms.ChoiceField(
        label="Метод аналізу",
        choices=[
            ("group_comparison", "Порівняння груп"),
            ("descriptive_summary", "Описова статистика"),
            ("cross_tabulation", "Таблиця перехрещення"),
        ],
        initial="group_comparison",
    )
    expected_result = forms.CharField(
        label="Очікуваний результат",
        widget=forms.Textarea(attrs={"rows": 3}),
        required=False,
    )

    def clean(self):
        cleaned_data = super().clean()
        date_from = cleaned_data.get("date_from")
        date_to = cleaned_data.get("date_to")
        if date_from and date_to and date_from > date_to:
            self.add_error("date_to", "Кінцева дата має бути не раніше початкової.")
        return cleaned_data


class DiscrepancyReviewForm(forms.ModelForm):
    class Meta:
        model = DiscrepancyReview
        fields = ("status", "reason")
        widgets = {"reason": forms.Textarea(attrs={"rows": 2})}

    def clean(self):
        cleaned_data = super().clean()
        if (
            cleaned_data.get("status")
            in {
                DiscrepancyReview.Status.EXPLAINED,
                DiscrepancyReview.Status.NEEDS_INVESTIGATION,
                DiscrepancyReview.Status.NOT_COMPARABLE,
            }
            and not cleaned_data.get("reason", "").strip()
        ):
            self.add_error(
                "reason",
                "Для завершеного рішення перевірки вкажіть підставу.",
            )
        return cleaned_data
