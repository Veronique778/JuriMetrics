"""V27.0.1 · веб-екран «Аналіз позовної заяви (PDF)». Той самий сервіс, що й у десктопі:
jurimetrics_ai.legal27.claim_report.analyze_pdf.

Сирий документ не записується: файл приймається ЛИШЕ в пам'ять (власний обробник завантаження з жорсткою межею, без
тимчасових файлів на диску), у сесію, повідомлення, журнали й БД нічого з документа не потрапляє; відповідь не
кешується (Cache-Control: no-store).
"""
from __future__ import annotations

import io
import threading

from django.contrib.auth.decorators import login_required
from django.core.files.uploadedfile import InMemoryUploadedFile
from django.core.files.uploadhandler import FileUploadHandler, StopUpload
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt, csrf_protect
from django.views.decorators.http import require_http_methods

from jurimetrics_ai.legal27 import claim_report as C

_LOCK = threading.Lock()
_CORPUS = {}


def get_corpus():
    """Корпус профілю програми (той самий, що відкриває десктоп)."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from .custom_service import artifact_home
    home = artifact_home()
    with _LOCK:
        if str(home) not in _CORPUS:
            _CORPUS[str(home)] = LegalCorpus22(home)
        return _CORPUS[str(home)]


class MemoryOnlyCappedUpload(FileUploadHandler):
    """Лише пам'ять, межа C.MAX_BYTES; більший файл відкидається без запису на диск."""
    def __init__(self, request=None):
        super().__init__(request)
        self.too_large = False
        self.buf = None

    def handle_raw_input(self, input_data, META, content_length, boundary, encoding=None):
        if content_length and content_length > C.MAX_BYTES + 1024 * 1024:
            self.too_large = True
            self.size_hint = content_length

    def new_file(self, *args, **kwargs):
        super().new_file(*args, **kwargs)
        self.buf = io.BytesIO()

    def receive_data_chunk(self, raw_data, start):
        if self.too_large:
            return None
        if self.buf.tell() + len(raw_data) > C.MAX_BYTES:
            self.too_large = True
            self.size_hint = self.buf.tell() + len(raw_data)
            self.buf = io.BytesIO()
            raise StopUpload(connection_reset=False)
        self.buf.write(raw_data)
        return None

    def file_complete(self, file_size):
        if self.too_large or self.buf is None:
            return None
        self.buf.seek(0)
        return InMemoryUploadedFile(self.buf, self.field_name, self.file_name, self.content_type, file_size, self.charset)


def _respond(request, rep):
    if request.GET.get('format') == 'json' or 'application/json' in request.headers.get('Accept', ''):
        resp = JsonResponse(rep, json_dumps_params={'ensure_ascii': False})
    else:
        ok = bool(rep) and rep.get('status') in ('answered', 'refused')
        resp = render(request, 'legal_ai/claim_report.html', {'report': rep, 'sections': C.view_sections(rep) if rep else None,
                                                              'max_mb': C.MAX_BYTES // 1048576,
                                                              # V27.0.1-hf2: готовий звіт вбудовано в цю ж відповідь (data:),
                                                              # завантажується лише кліком користувача; на сервері не зберігається
                                                              'download_uri': C.report_data_uri(rep) if ok else None,
                                                              'download_name': C.report_filename(rep) if ok else None})
    resp['Cache-Control'] = 'no-store'
    return resp


@login_required
@csrf_exempt                       # обробник завантаження треба встановити ДО читання тіла; CSRF перевіряється нижче
@require_http_methods(['GET', 'POST'])
def claim_report(request):
    if request.method == 'GET':
        return _respond(request, None)
    h = MemoryOnlyCappedUpload(request)
    request.upload_handlers = [h]
    return _claim_post(request, h)


@csrf_protect
def _claim_post(request, h):
    f = request.FILES.get('pdf')
    if h.too_large:
        size = getattr(h, 'size_hint', C.MAX_BYTES + 1)
        rep = {'version': C.VERSION, 'status': 'rejected_input', 'input': {'bytes': size},
               'error': {'code': 'too_large', 'message': C.ERRORS['too_large'].format(mb=size / 1048576, lim=C.MAX_BYTES // 1048576)}}
        return _respond(request, rep)
    if f is None:
        rep = {'version': C.VERSION, 'status': 'rejected_input', 'input': {'bytes': 0},
               'error': {'code': 'empty_file', 'message': C.ERRORS['empty_file']}}
        return _respond(request, rep)
    data = f.read()
    rep = C.analyze_pdf(get_corpus, data, filename=f.name)
    del data
    return _respond(request, rep)
