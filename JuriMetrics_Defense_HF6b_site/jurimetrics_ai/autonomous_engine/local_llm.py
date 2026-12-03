"""НЕОБОВ'ЯЗКОВИЙ адаптер локальної загальної LLM — V26.3: ЗАБОРОНЕНО ПОЛІТИКОЮ (відмовляє на будь-якій адресі).

V26.3: сторонні попередньо навчені моделі (у т. ч. локальні Ollama / llama.cpp) суперечать політиці JuriMetrics V26
(лише моделі, навчені з нуля на підтверджених рішеннях). Конструктор завжди піднімає LocalLLMError з поясненням; перевірку
адреси (лише loopback) збережено, щоб відмова для зовнішніх адрес мала точну причину.


Що це і чим НЕ є:
  * це НЕ частина власної моделі JuriMetrics. Якщо ви запускаєте на своєму комп'ютері сторонню
    попередньо навчену модель (наприклад, через Ollama або llama.cpp server), її ваги — чужі;
  * адаптер дозволяє ЛИШЕ адреси localhost/127.0.0.1/::1 — жодних хмарних API, ключів чи передачі
    запитів назовні;
  * LLM отримує вже знайдені факти й цитати і може тільки переформулювати підсумок. Будь-який номер
    справи у відповіді LLM, якого немає серед джерел, — підстава відкинути її відповідь (перевірка
    обґрунтованості). Основна відповідь AI завжди формується без LLM.
"""
from __future__ import annotations

import ipaddress
import json
import re
import urllib.request
from urllib.parse import urlsplit

from .norms import parse_case_number


class LocalLLMError(RuntimeError):
    pass


def is_loopback_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        return False
    host = parts.hostname
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LocalLLM:
    def __init__(self, url: str = 'http://127.0.0.1:11434/api/generate', model: str = '', timeout: float = 60.0):
        if not is_loopback_url(url):
            raise LocalLLMError('Дозволено лише локальну адресу (localhost / 127.0.0.1). Зовнішні сервіси заборонені.')
        raise LocalLLMError('V26: сторонні попередньо навчені мовні моделі (навіть локальні) заборонені політикою JuriMetrics')
        self.url, self.model, self.timeout = url, model, timeout

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # без системних проксі
        with opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode('utf-8'))

    def rephrase(self, grounded_text: str, allowed_case_numbers: set[str]) -> str:
        prompt = ('Перекажи українською стисло і точно наведений аналіз. Не додавай нових фактів, справ, норм чи посилань. '
                  'Якщо чогось немає в тексті — не вигадуй.\n\n' + grounded_text[:12000])
        if self.url.rstrip('/').endswith('/api/generate'):
            data = self._post({'model': self.model, 'prompt': prompt, 'stream': False})
            out = data.get('response', '')
        else:  # сумісний локальний сервер /v1/chat/completions
            data = self._post({'model': self.model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.1})
            out = (data.get('choices') or [{}])[0].get('message', {}).get('content', '')
        unknown = [n for n in parse_case_number(out) if n not in allowed_case_numbers]
        if unknown:
            raise LocalLLMError(f'Відповідь LLM відхилено: згадано справи, яких немає серед джерел ({", ".join(unknown[:3])}).')
        if re.search(r'https?://', out) and not re.search(r'reyestr\.court\.gov\.ua', out):
            raise LocalLLMError('Відповідь LLM відхилено: містить сторонні посилання.')
        return out.strip()
