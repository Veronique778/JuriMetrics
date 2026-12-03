"""Staff-only human-in-the-loop review interface; safe GET, CSRF-protected POST."""
from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.db import transaction
from django.db.models import Q, Exists, OuterRef
from collections import Counter
from jurimetrics_ai.preflight import split_preflight
from django.core.paginator import Paginator
from django.shortcuts import render,redirect,get_object_or_404
from django.utils import timezone
from django.views.decorators.http import require_http_methods
from .forms import ReviewForm, VerificationForm, IndependentVoteForm
from control_center.services import record_event
from .models import LegalPair,LegalRecord,PairVote
from .services import (group_from_case_number,progress,custom_model_available,compare_using_trained_model,
                       record_edit_token,pair_edit_token,vote_evidence_token)

@staff_member_required
@require_http_methods(['GET'])
def training_status(request):
    """Read-only training gate. No training via GET/HTTP requests."""
    stats = progress()
    blockers = Counter()
    group_map = {}
    for record in LegalRecord.objects.all().iterator():
        gaps = record.training_gaps
        for gap in gaps:
            blockers[gap] += 1
        if not gaps:
            group_map[record.case_id] = record.case_group
    labels = []
    for pair in LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes'):
        if pair.training_ready:
            labels.append((pair.left_id,pair.right_id,pair.training_label))
    diagnosis = split_preflight(group_map, labels, seed=42)
    return render(request,'legal_ai/training.html',
                  {'stats':stats,'diagnosis':diagnosis,'missing':blockers.most_common(12),
                   'model_available':custom_model_available()})


@staff_member_required
@require_http_methods(['GET'])
def index(request):
    stats=progress()
    pairs=(LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes')
           .annotate(my_voted=Exists(PairVote.objects.filter(pair_id=OuterRef('pk'),reviewer=request.user))).all())
    status=request.GET.get('status','')
    if request.user.is_superuser and status in {x for x,_ in LegalPair.Status.choices}:pairs=pairs.filter(status=status)
    elif request.user.is_superuser and status == 'stale':
        # Evaluated below, after query, because digest depends on current content.
        pairs=[p for p in pairs if p.label is not None and not p.current_review]
    q=request.GET.get('q','').strip()[:100]
    if q:
        if isinstance(pairs,list):pairs=[p for p in pairs if q.lower() in p.left_id.lower() or q.lower() in p.right_id.lower()]
        else:pairs=pairs.filter(Q(left_id__icontains=q)|Q(right_id__icontains=q))
    priority=request.GET.get('priority','')
    if priority in ('ВИСОКИЙ','СЕРЕДНІЙ','НИЗЬКИЙ'):
        if isinstance(pairs,list):pairs=[p for p in pairs if p.priority==priority]
        else:pairs=pairs.filter(priority=priority)
    pager=Paginator(pairs,20)
    return render(request,'legal_ai/index.html',{'stats':stats,'model_available':custom_model_available(),'page_obj':pager.get_page(request.GET.get('page')),
                                                'q':q,'status':status,'priority':priority})


@staff_member_required
@require_http_methods(['GET','POST'])
def pair_detail(request,pk):
    pair=get_object_or_404(LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes'),pk=pk)
    form=ReviewForm(request.POST or None,instance=pair,
                    initial={'review_token':pair_edit_token(pair)} if request.method=='GET' else None)
    if request.method=='POST' and form.is_valid():
        with transaction.atomic():
            pair=LegalPair.objects.select_for_update().select_related('left','right').get(pk=pk)
            if form.cleaned_data['review_token'] != pair_edit_token(pair):
                form.add_error(None, 'Пара або її джерела змінилися після відкриття сторінки. Онови сторінку та перевір дані повторно.')
            else:
                dual = pair.vote_summary
                adjudicate = dual['state'] == 'disputed'
                voter_ids = set(pair.votes.values_list('reviewer_id', flat=True))
                if adjudicate and (not request.user.is_superuser or request.user.pk in voter_ids):
                    form.add_error(None, 'Спірну пару може вирішувати тільки незалежний суперкористувач, який не голосував раніше.')
                if form.errors:
                    return render(request, 'legal_ai/pair.html', {'pair':pair,'form':form,
                        'vote_form':IndependentVoteForm(initial={'evidence_token':vote_evidence_token(pair)}),
                        'my_vote':pair.votes.filter(reviewer=request.user).first(),
                        'vote_summary':dual,'prediction':None,'prediction_error':None,
                        'left_gaps':pair.left.training_gaps,'right_gaps':pair.right.training_gaps,
                        'model_available':False,'blind':True})
                pair.status=form.cleaned_data['status']
                pair.is_adjudicated = bool(adjudicate and pair.status in (pair.Status.SIMILAR,pair.Status.DIFFERENT))
                pair.rationale=form.cleaned_data['rationale'].strip()
                if pair.status in (pair.Status.SIMILAR,pair.Status.DIFFERENT):
                    pair.reviewer=request.user
                    pair.reviewed_at=timezone.now()
                    pair.left_digest=pair.left.evidence_digest
                    pair.right_digest=pair.right.evidence_digest
                else:
                    pair.reviewer=None
                    pair.reviewed_at=None
                    pair.left_digest=''
                    pair.right_digest=''
                pair.full_clean()
                pair.save()
                record_event(user=request.user,
                             action='pair_reviewed' if pair.label is not None else 'pair_cleared',
                             target_type='legal_pair',target_id=pair.pk,
                             summary=pair.get_status_display())
        if not form.errors:
            messages.success(request,'Експертну мітку збережено. У навчання вона потрапить лише після підтвердження обох рішень.')
            return redirect('legal_ai:pair',pk=pair.pk)
    pair.refresh_from_db()
    # Blind protocol: never show votes, hints or ML prediction before own vote;
    # only show model output once the independent consensus is finalized.
    pair = LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes').get(pk=pk)
    my_vote = next((v for v in pair.votes.all() if v.reviewer_id == request.user.pk), None)
    vote_summary=pair.vote_summary
    blind = my_vote is None
    may_adjudicate = (vote_summary['state'] == 'disputed' and request.user.is_superuser
                       and all(v.reviewer_id != request.user.pk for v in pair.votes.all()))
    prediction=None
    prediction_error=None
    if request.method=='GET' and request.GET.get('predict')=='1' and vote_summary['label'] is not None:
        try:prediction=compare_using_trained_model(pair)
        except (ValueError,ImportError,OSError,RuntimeError) as exc:
            prediction_error=str(exc)
    next_pending_id = (LegalPair.objects.filter(pk__gt=pair.pk, status=LegalPair.Status.PENDING)
                       .order_by('pk').values_list('pk', flat=True).first())
    return render(request,'legal_ai/pair.html',{'pair':pair,'form':form,
                        'next_pending_id':next_pending_id,
                        'left_gaps':pair.left.training_gaps,'right_gaps':pair.right.training_gaps,
                        'prediction':prediction,'prediction_error':prediction_error,
                        'model_available':custom_model_available() and vote_summary['label'] is not None,
                        'vote_form':IndependentVoteForm(initial={'evidence_token':vote_evidence_token(pair)}),
                        'my_vote':my_vote, 'vote_summary':vote_summary, 'blind':blind,
                        'may_adjudicate':may_adjudicate})


@staff_member_required
@require_http_methods(['GET','POST'])
def record_detail(request,case_id):
    record=get_object_or_404(LegalRecord,pk=case_id)
    form=VerificationForm(request.POST or None,request.FILES or None,instance=record,
                          initial={'review_token':record_edit_token(record)} if request.method=='GET' else None)
    if request.method=='POST' and form.is_valid():
        with transaction.atomic():
            record=LegalRecord.objects.select_for_update().get(pk=case_id)
            if form.cleaned_data['review_token'] != record_edit_token(record):
                form.add_error(None, 'Рішення змінилося після відкриття сторінки. Онови сторінку та звір факти заново.')
            else:
                for name in form.Meta.fields:
                    setattr(record,name,form.cleaned_data[name])
                # Never trust user-entered family grouping. One case number => one stable group.
                record.case_group=group_from_case_number(record.case_number)
                attest=form.cleaned_data['attest']
                if attest:
                    record.source_verified=True
                    record.full_text_verified=True
                    record.facts_verified=True
                    record.verified_by=request.user
                    record.verified_at=timezone.now()
                else:
                    record.source_verified=False
                    record.full_text_verified=False
                    record.facts_verified=False
                    record.verified_by=None
                    record.verified_at=None
                record.full_clean()
                record.save()
                record_event(user=request.user,
                             action='record_verified' if attest else 'record_draft_saved',
                             target_type='legal_record',target_id=record.case_id,
                             summary='verified' if attest else 'draft')
        if not form.errors:
            messages.success(request,'Картку збережено. '+('Перевірку засвідчено користувачем.' if attest else 'Статус джерела — непідтверджено / чернетка.'))
            return redirect('legal_ai:record',case_id=case_id)
    return render(request,'legal_ai/record.html',{'record':record,'form':form,'gaps':record.training_gaps})


@staff_member_required
@require_http_methods(['POST'])
def independent_vote(request, pk):
    """Blind human judgment, with evidence binding and an audit event.

    GET cannot mutate data. Model outputs and other votes are not sent to the form.
    """
    pair = get_object_or_404(LegalPair, pk=pk)
    form = IndependentVoteForm(request.POST)
    if not form.is_valid():
        from django.http import HttpResponseBadRequest
        return HttpResponseBadRequest('Некоректна мітка або недостатнє обґрунтування.')
    from django.http import HttpResponseBadRequest
    with transaction.atomic():
        pair = LegalPair.objects.select_for_update().select_related('left','right').get(pk=pk)
        if form.cleaned_data['evidence_token'] != vote_evidence_token(pair):
            return HttpResponseBadRequest('Дані змінилися. Онови сторінку й перевір рішення повторно.')
        # Once two independent binary reviews are present, the decision is frozen.
        # Otherwise a voter could view the outcome and then retroactively edit it.
        if pair.vote_summary['state'] in ('agreed', 'disputed', 'adjudicated'):
            from django.http import HttpResponse
            return HttpResponse('Незалежне оцінювання завершено. Для нових фактів перевірте оригінали заново.', status=409)
        vote, created = PairVote.objects.update_or_create(pair=pair, reviewer=request.user, defaults={
            'status':form.cleaned_data['status'],
            'rationale':form.cleaned_data['rationale'].strip(),
            'left_digest':pair.left.evidence_digest,
            'right_digest':pair.right.evidence_digest,
        })
        vote.full_clean()
        # Editing any vote invalidates previously issued adjudication.
        if pair.is_adjudicated:
            pair.is_adjudicated = False
            pair.save(update_fields=['is_adjudicated'])
        record_event(user=request.user,action='pair_vote_submitted',
                     target_type='legal_pair',target_id=pair.pk,
                     summary='independent assessment saved; outcome withheld')
    messages.success(request,'Незалежну оцінку збережено. Вона буде врахована лише за підтверджених джерел.')
    return redirect('legal_ai:pair',pk=pk)

@staff_member_required
@require_http_methods(['GET','POST'])
def semantic_v10(request):
    """No input exposed in GET URLs/logs; permissions + CSRF protect POST."""
    from .semantic_v10 import semantic_search
    scope='verified'
    query=''
    outcome=None
    err=''
    article=''
    part=''
    if request.method=='POST':
        scope=request.POST.get('scope','verified')
        if scope not in ('verified','preliminary','synthetic'):
            scope='verified'
        query=request.POST.get('query','')
        article=request.POST.get('article','').strip()[:50]
        part=request.POST.get('part','').strip()[:30]
        try:
            outcome=semantic_search(query,scope=scope,article=article,part=part,top=12)
        except (ValueError,RuntimeError,OSError,ImportError) as exc:
            err=str(exc)
    return render(request,'legal_ai/semantic_v10.html',
                  {'semantic_query':query,'semantic_scope':scope,'semantic_result':outcome,
                   'semantic_error':err,'semantic_article':article,'semantic_part':part})

@staff_member_required
@require_http_methods(['GET'])
def quality_lab_v10_2(request):
    """Evidence-first review queue; only references and missing fields, never raw text."""
    from .quality_v10_2 import quality_report
    report=quality_report(limit=60)
    return render(request,'legal_ai/quality_v10_2.html',{'report':report})
