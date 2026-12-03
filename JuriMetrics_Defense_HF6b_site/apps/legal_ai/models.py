"""Separated research labeling workspace. Not verified court findings by default."""
import hashlib
import json
import re
from urllib.parse import urlsplit

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

SAFE_ID = re.compile(r"^[0-9A-Za-z_.:-]{1,100}$")
# Conservative guard against outcome leakage in manually extracted factual features.
OUTCOME_LEAK = re.compile(r"\b(?:ПОСТАНОВИВ|УХВАЛИВ|ВИРІШИВ|\bнаклад(?:ено|ення|ати)\s+штраф|"
                          r"закри(?:ти|то)\s+провадження|визнано\s+винн(?:им|ою))\b",re.I)


def registry_url_matches(case_id, url):
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and parsed.hostname == "reyestr.court.gov.ua"
                and not parsed.username and not parsed.password and parsed.port in (None, 443)
                and parsed.path.rstrip("/") == "/Review/" + case_id and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


class LegalRecord(models.Model):
    case_id = models.CharField(max_length=100, primary_key=True)
    case_number = models.CharField(max_length=120, blank=True)
    case_group = models.CharField(max_length=100, blank=True)
    text = models.TextField(blank=True)
    facts = models.TextField(blank=True)
    procedure = models.TextField(blank=True)
    statute = models.CharField(max_length=100, blank=True)
    article = models.CharField(max_length=80, blank=True)
    part = models.CharField(max_length=40, blank=True)
    law_version = models.CharField(max_length=200, blank=True)
    stage = models.CharField(max_length=160, blank=True)
    outcome = models.CharField(max_length=255, blank=True)
    decision_date = models.DateField(null=True, blank=True)
    court = models.CharField(max_length=255, blank=True)
    source_url = models.URLField(max_length=500, blank=True)
    source_verified = models.BooleanField(default=False)
    full_text_verified = models.BooleanField(default=False)
    facts_verified = models.BooleanField(default=False)
    verified_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    verified_at = models.DateTimeField(null=True, blank=True)
    verification_note = models.TextField(blank=True)
    is_synthetic = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ('case_id',)
        verbose_name = 'Рішення для розмітки'
        verbose_name_plural = 'Рішення для розмітки'

    def clean(self):
        if not SAFE_ID.fullmatch(self.case_id or ''):
            raise ValidationError({'case_id': 'Неприпустимий ідентифікатор.'})
        if (len(self.text) > 80_000 or len(self.facts) > 12_000 or len(self.procedure) > 4_000
                or len(self.verification_note) > 4_000):
            raise ValidationError('Надто довгий текст. Перевірте обмеження.')
        if self.source_verified and not registry_url_matches(self.case_id, self.source_url):
            raise ValidationError({'source_url': 'Підтвердження можливе лише для точної HTTPS-адреси ЄДРСР із цим ID.'})
        if self.source_verified and (not self.full_text_verified or not self.facts_verified):
            raise ValidationError('Для підтвердження потрібні і повний текст, і окремі перевірені факти.')

    @property
    def safe_source_url(self):
        """Only render exact official EDRSR document links in the reviewer workspace."""
        return self.source_url if registry_url_matches(self.case_id, self.source_url) else ''

    @property
    def evidence_digest(self):
        fields = ['case_number','case_group','text','facts','procedure','statute','article','part',
                  'law_version','stage','outcome','decision_date','court','source_url','source_verified',
                  'full_text_verified','facts_verified','is_synthetic']
        values = {key: str(getattr(self,key)) for key in fields}
        return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()

    @property
    def training_gaps(self):
        gaps=[]
        for key in ('source_verified','full_text_verified','facts_verified'):
            if not getattr(self,key): gaps.append(key)
        for key in ('case_number','case_group','statute','article','part','law_version', 'court','stage'):
            if not getattr(self,key).strip(): gaps.append(key)
        if self.is_synthetic: gaps.append('synthetic')
        if not self.decision_date: gaps.append('date')
        if not registry_url_matches(self.case_id,self.source_url): gaps.append('source_url')
        if len(self.text.strip()) < 700: gaps.append('full_text_short')
        if len(self.facts.strip()) < 50 or len(self.facts.split()) < 7: gaps.append('facts_short')
        if self.facts.strip() == self.text.strip(): gaps.append('facts_copied_from_full_text')
        if OUTCOME_LEAK.search(self.facts): gaps.append('potential_outcome_leakage')
        if self.verified_by_id is None or not self.verified_at: gaps.append('reviewer')
        return gaps

    @property
    def training_ready(self):
        return not self.training_gaps

    def __str__(self):
        return self.case_id


class LegalPair(models.Model):
    class Status(models.TextChoices):
        PENDING='pending','Не розмічено'
        SIMILAR='similar','Зіставні'
        DIFFERENT='different','Не зіставні'
        UNKNOWN='unknown','Недостатньо даних'

    left = models.ForeignKey(LegalRecord, to_field='case_id', on_delete=models.CASCADE, related_name='left_pairs')
    right = models.ForeignKey(LegalRecord, to_field='case_id', on_delete=models.CASCADE, related_name='right_pairs')
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING)
    rationale = models.TextField(blank=True)
    reviewer = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    is_adjudicated = models.BooleanField(default=False)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    left_digest = models.CharField(max_length=64, blank=True)
    right_digest = models.CharField(max_length=64, blank=True)
    similarity_hint = models.FloatField(null=True, blank=True)
    priority = models.CharField(max_length=20, default='СЕРЕДНІЙ')
    assistant_reason = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['left','right'], name='legalai_pair_unique'),
                       models.CheckConstraint(condition=~models.Q(left=models.F('right')), name='legalai_pair_distinct')]
        ordering = ('id',)

    def clean(self):
        if self.left_id == self.right_id:
            raise ValidationError('Не можна зіставляти рішення із самим собою.')
        if len(self.rationale) > 3_000:
            raise ValidationError('Занадто довге обґрунтування (максимум 3000 символів).')
        if self.status in (self.Status.SIMILAR, self.Status.DIFFERENT):
            if len(self.rationale.strip()) < 15:
                raise ValidationError('Потрібне обґрунтування від 15 символів.')

    @property
    def label(self):
        return {self.Status.SIMILAR:1, self.Status.DIFFERENT:0}.get(self.status)

    @property
    def current_review(self):
        return (self.label is not None and self.reviewer_id is not None and self.reviewed_at is not None
                and self.left_digest == self.left.evidence_digest
                and self.right_digest == self.right.evidence_digest)

    @property
    def vote_summary(self):
        from jurimetrics_ai.annotation_protocol import resolve_votes
        votes = list(self.votes.all())
        judgement = ({'status': self.status, 'reviewer_id': self.reviewer_id,
                      'left_digest': self.left_digest, 'right_digest': self.right_digest,
                      'is_adjudicated': self.is_adjudicated} if self.current_review else None)
        return resolve_votes([{'reviewer_id': v.reviewer_id, 'status': v.status,
                               'left_digest': v.left_digest, 'right_digest': v.right_digest}
                              for v in votes], left_digest=self.left.evidence_digest,
                             right_digest=self.right.evidence_digest,
                             adjudication=judgement)

    @property
    def training_label(self):
        return self.vote_summary['label']

    @property
    def training_ready(self):
        return (self.training_label is not None and self.left.training_ready
                and self.right.training_ready)


class PairVote(models.Model):
    """One evidence-bound, independently submitted assessment per reviewer.

    Never exposes other reviewers' labels before the user's own submission.
    """
    pair = models.ForeignKey(LegalPair, on_delete=models.CASCADE, related_name='votes')
    reviewer = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT)
    status = models.CharField(max_length=12, choices=[
        (LegalPair.Status.SIMILAR, 'Зіставні'),
        (LegalPair.Status.DIFFERENT, 'Не зіставні'),
        (LegalPair.Status.UNKNOWN, 'Недостатньо даних'),
    ])
    rationale = models.TextField()
    left_digest = models.CharField(max_length=64)
    right_digest = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['pair', 'reviewer'], name='legalai_unique_pair_vote')]
        ordering = ('created_at', 'pk')

    def clean(self):
        if self.status not in {self.pair.Status.SIMILAR, self.pair.Status.DIFFERENT, self.pair.Status.UNKNOWN}:
            raise ValidationError('Некоректна мітка рецензента.')
        if self.status != self.pair.Status.UNKNOWN and not 15 <= len(self.rationale.strip()) <= 3000:
            raise ValidationError('Обґрунтування повинно містити 15–3000 символів.')
        if len(self.rationale) > 3000:
            raise ValidationError('Коментар занадто довгий.')
