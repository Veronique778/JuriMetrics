"""Shared conservative legal gate; stdlib-only and independent of any ML runtime."""
from .factual_constraints import possible_fact_conflicts


def legal_gate(a, b) -> tuple[str, list[str]]:
    """A high text score cannot overrule a known legal incompatibility."""
    names = [("statute", "кодекси"), ("article", "статті"), ("part", "частини"), ("law_version", "редакції закону")]
    mismatch = [label for name, label in names if getattr(a, name) and getattr(b, name) and getattr(a, name) != getattr(b, name)]
    if a.stage and b.stage and a.stage.strip().casefold() != b.stage.strip().casefold():
        mismatch.append("процесуальні стадії")
    if mismatch:
        return "incompatible", [f"Різні {', '.join(mismatch)}"]
    missing = [label for name, label in names if not getattr(a, name) or not getattr(b, name)]
    if missing:
        return "needs_review", [f"Неповні метадані: {', '.join(missing)}"]
    if a.kind == 'real' and b.kind == 'real' and (not a.stage or not b.stage):
        return "needs_review", ["Не підтверджено процесуальну стадію обох проваджень"]
    if not a.facts or not b.facts:
        return "needs_review", ["Бракує виділених фактичних обставин"]
    conflicts = possible_fact_conflicts(a.facts, b.facts)
    if conflicts:
        return "needs_review", ["Різні або заперечені обставини — ручна перевірка: " + "; ".join(conflicts)]
    return "eligible", []

