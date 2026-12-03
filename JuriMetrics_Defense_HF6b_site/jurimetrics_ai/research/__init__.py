"""JuriMetrics 21.0 · Research Intelligence Platform — дослідницькі підсистеми поверх автономного рушія v20.x.

``ResearchPlatform(engine)`` — єдина точка доступу:
  .cards           — Case Intelligence (картки справ, виправлення, історія);
  .retrieval       — пошук v2 (FTS5 + семантика + обставини, пояснюване ранжування);
  .assistant       — дослідницький контекст діалогу;
  .lab             — наукова лабораторія (когорти, експерименти, гіпотези, відтворюваність);
  .contradictions()— Contradiction Intelligence 2.0;
  .graph(...)      — граф знань;
  .training        — центр розмітки, навчання й оцінювання;
  .reports         — генератор наукових звітів.
Жодна підсистема не звертається до мережі чи зовнішніх AI API."""
from __future__ import annotations

PLATFORM_VERSION = '21.0'


class ResearchPlatform:
    def __init__(self, engine, *, app_version: str = PLATFORM_VERSION):
        from .case_intel import CardStore
        from .context import ResearchAssistant
        from .lab import Lab
        from .report import ReportGenerator
        from .retrieval2 import FtsIndex, Retrieval2
        from .schema import ensure_schema
        from .training_center import TrainingCenter
        self.engine = engine
        self.schema = ensure_schema(engine.storage, app_version=app_version)
        self.fts = FtsIndex(engine.storage, self.schema.get('fts_mode', ''))
        self.cards = CardStore(engine.storage, engine.onto)
        self.retrieval = Retrieval2(engine, self.fts)
        self.lab = Lab(engine)
        self.training = TrainingCenter(engine)
        self.reports = ReportGenerator(self)
        self.assistant = ResearchAssistant(self)

    def contradictions(self, *, edition_boundaries=None):
        from .contradiction2 import ContradictionAnalyzer
        return ContradictionAnalyzer(self.engine, edition_boundaries=edition_boundaries)

    def graph(self, case_ids, **kw):
        from .knowledge_graph import build
        return build(self.engine, case_ids, **kw)

    def sync_index(self, progress=None) -> dict:
        return self.fts.sync(progress=progress)
