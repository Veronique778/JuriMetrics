"""JuriMetrics v20 — автономний локальний юридичний AI (autonomous_engine).

Єдина точка входу: AutonomousLegalAI (engine.py). Працює повністю локально, без зовнішніх AI-API,
без ключів і без мережі. Складники:
  understanding — розуміння запиту (uk/ru/en), ontology/matcher — поняття зі статусом,
  retrieval — гібридний пошук, comparison — порівняння за 12 критеріями,
  precedent — твердження з цитатами, statistics — юриметрія, importer — законний імпорт,
  nn/training/annotation — власна нейромережа JM-PairNet і навчання на перевірених даних.
"""
from .engine import AIResponse, AutonomousLegalAI, ENGINE_VERSION

__all__ = ['AutonomousLegalAI', 'AIResponse', 'ENGINE_VERSION']
