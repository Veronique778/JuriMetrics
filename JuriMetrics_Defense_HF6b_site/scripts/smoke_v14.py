#!/usr/bin/env python3
"""Zero-extra-dependency regression gate; no database or internet required."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from apps.analysis.narrative_discovery import understand
from jurimetrics_ai.legal_intelligence_v12 import extract
from jurimetrics_ai.factual_constraints import evidence_flags
from apps.workspace.suggestions import suggest

assert 'road_person_collision' in understand('Водійка наїхала на пішохідку').events
assert not understand('Водійка не наїхала на пішохідку').events
assert understand('Суд дав їй 3 роки тюрми').years == 3
assert understand('Суд не дав їй 3 роки тюрми').years is None
assert extract('Суд не призначив три роки')['sentencing_mention'] is None
assert evidence_flags('Потерпіла не вижила').get('fatality')=='fatal'
assert suggest('водійка наїхала на пішохідку')[0]['id']=='road'
assert suggest('відмовився від огляду')[0]['id']=='alcohol'
print('PASS: v14 language smoke, no database or AI model required.')
