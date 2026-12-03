"""Short-lived visitor search history, transferred to account after sign-in.

Guest histories live in Django's server-side session, *not* public URLs. For a
real account the existing SavedActivity table remains authoritative.
"""
from __future__ import annotations
from datetime import datetime,timezone

KEY='jm_guest_history_v17'


def record_guest_search(request, values):
    if getattr(request.user,'is_authenticated',False):
        return
    from workspace.services import sanitize_params, has_meaningful_params
    params=sanitize_params('search',values)
    if not has_meaningful_params('search', params):
        return
    previous=request.session.get(KEY,[])
    previous=[p for p in previous if p.get('params')!=params]
    previous.insert(0, {'params':params,'title':(params.get('q') or params.get('article') or params.get('case_number') or 'Пошук')[:110],
                        'at':datetime.now(timezone.utc).isoformat()})
    request.session[KEY]=previous[:12]
    request.session.modified=True


def transfer_guest_searches(request):
    if not getattr(request.user,'is_authenticated',False):
        return 0
    from workspace.services import capture_activity
    entries=request.session.get(KEY,[])
    moved=0
    for entry in entries:
        params=entry.get('params')
        if isinstance(params,dict):
            if capture_activity(request,'search',params) is not None:
                moved+=1
    request.session.pop(KEY,None)
    request.session.modified=True
    return moved
