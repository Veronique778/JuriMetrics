from django import forms
from django.core.exceptions import ValidationError
from django.utils import timezone
from .models import LegalPair, LegalRecord, registry_url_matches, OUTCOME_LEAK


class ReviewForm(forms.ModelForm):
    review_token = forms.CharField(widget=forms.HiddenInput, required=True)
    class Meta:
        model = LegalPair
        fields = ('status', 'rationale')
        widgets = {'status':forms.Select(attrs={'class':'form-control'}),
                   'rationale':forms.Textarea(attrs={'rows':4,'maxlength':'3000','placeholder':'Які факти, норми та процесуальні умови обґрунтовують висновок?'})}

    def clean(self):
        data = super().clean()
        status = data.get('status')
        rationale = (data.get('rationale') or '').strip()
        if status in ('similar','different') and len(rationale)<15:
            self.add_error('rationale','Додайте юридичне обґрунтування від 15 символів.')
        if len(rationale)>3000:self.add_error('rationale','Завеликий коментар.')
        return data


class VerificationForm(forms.ModelForm):
    # Uploaded TXT is copied into the draft text field. It never sets verified flags.
    text_file = forms.FileField(required=False, label='Імпортувати TXT (UTF-8, до 150 КБ)',
                                help_text='Лише .txt; оригінал усе одно потрібно перевірити вручну.')
    review_token = forms.CharField(widget=forms.HiddenInput, required=True)
    attest = forms.BooleanField(required=False, label='Я особисто звірив(ла) повний текст, факти та реквізити з оригіналом; це не автоматична перевірка')

    class Meta:
        model = LegalRecord
        fields = ('case_number','text','facts','procedure','statute','article','part',
                  'law_version','stage','outcome','decision_date','court','source_url','verification_note')
        widgets = {'decision_date':forms.DateInput(attrs={'type':'date'}),
                   'text':forms.Textarea(attrs={'rows':12,'maxlength':'80000'}),
                   'facts':forms.Textarea(attrs={'rows':5,'maxlength':'12000'}),
                   'procedure':forms.Textarea(attrs={'rows':3,'maxlength':'4000'}),
                   'verification_note':forms.Textarea(attrs={'rows':3})}

    def clean(self):
        data=super().clean()
        upload = data.get('text_file')
        if upload:
            if not upload.name.lower().endswith('.txt') or upload.size > 150_000 or upload.size <= 0:
                self.add_error('text_file', 'Дозволено лише .txt обсягом до 150 КБ.')
            else:
                try:
                    raw = upload.read(150_001)
                    if len(raw) > 150_000 or b'\x00' in raw:
                        raise ValueError('Надто великий або бінарний файл')
                    extracted = raw.decode('utf-8-sig', errors='strict')
                    if len(extracted) > 80_000:
                        raise ValueError('Текст перевищує обмеження 80 000 символів')
                    if data.get('text', '').strip():
                        self.add_error('text_file','Очисти поле повного тексту, якщо хочеш імпортувати TXT.')
                    else:
                        data['text'] = extracted
                except (UnicodeError, ValueError):
                    self.add_error('text_file', 'Не вдалося прочитати UTF-8 TXT (без бінарних даних).')
        if self.cleaned_data.get('attest'):
            missing=[]
            for key in ('case_number','statute','article','part','law_version','stage','court'):
                if not str(data.get(key) or '').strip():missing.append(key)
            if data.get('decision_date') is None:missing.append('decision_date')
            if len((data.get('text') or '').strip())<700:missing.append('text (мінімум 700 символів)')
            if len((data.get('facts') or '').strip())<50 or len((data.get('facts') or '').split())<7:missing.append('facts (мінімум 50 символів / 7 слів)')
            if (data.get('facts') or '').strip() == (data.get('text') or '').strip():missing.append('facts мають бути окремою вибіркою без результату')
            if OUTCOME_LEAK.search(data.get('facts') or ''):missing.append('facts містять формулювання судового результату')
            if not registry_url_matches(self.instance.case_id,data.get('source_url','')):missing.append('source_url')
            if missing: raise ValidationError('Для підтвердження заповніть і перевірте: '+', '.join(missing))
        else:
            # Prevent previously verified instance flags from blocking draft edits in ModelForm._post_clean.
            self.instance.source_verified=False
            self.instance.full_text_verified=False
            self.instance.facts_verified=False
        return data

class IndependentVoteForm(forms.Form):
    """Independent blind vote; no auto-label or model value is ever prefilled."""
    evidence_token = forms.CharField(widget=forms.HiddenInput)
    status = forms.ChoiceField(choices=[
        ('', 'Оберіть юридичну оцінку'),
        ('similar', 'Зіставні за юридично значущими обставинами'),
        ('different', 'Не зіставні'),
        ('unknown', 'Недостатньо даних'),
    ], widget=forms.Select(attrs={'class': 'form-control'}))
    rationale = forms.CharField(max_length=3000, widget=forms.Textarea(attrs={
        'rows': 5, 'maxlength': 3000,
        'placeholder': 'Чому умови юридично зіставні або не зіставні? Які факти вирішальні?',
    }))

    def clean(self):
        data = super().clean()
        rationale = (data.get('rationale') or '').strip()
        if data.get('status') in ('similar', 'different') and len(rationale) < 15:
            self.add_error('rationale', 'Потрібно щонайменше 15 символів обґрунтування.')
        if data.get('status') == 'unknown' and not rationale:
            self.add_error('rationale', 'Опишіть, яких даних бракує.')
        return data
