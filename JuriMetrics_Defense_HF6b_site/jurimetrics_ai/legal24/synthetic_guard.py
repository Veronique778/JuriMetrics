"""V24.1: єдиний запобіжник — будь-який режим «demo / synthetic / smoke» працює ЛИШЕ всередині pytest з JM_TEST_FIXTURES=1.

У production-збірці генераторів синтетики фізично немає (див. scripts/check_release_clean.py), а цей запобіжник гарантує,
що навіть застарілий виклик з прапорцем allow_demo / allow_synthetic / demo=True завершиться помилкою, а не навчанням.
"""
from __future__ import annotations


class SyntheticForbidden(ValueError):
    pass


def forbid_synthetic(flag, where: str) -> None:
    if not flag:
        return
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    if not fixtures_allowed():
        raise SyntheticForbidden(f'{where}: синтетичні / демонстраційні дані заборонені у JuriMetrics (навчання, статистика, пошук).')
