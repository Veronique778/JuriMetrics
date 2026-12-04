"""Clearly fictional examples; optional DB seeding labels them synthetic."""
from dataclasses import dataclass
from datetime import date

@dataclass
class DemoDecision:
    pk: int
    case_number: str
    article: str
    article_part: str
    circumstances: str
    outcome: str
    decision_date: date
    court_name: str = 'ВИГАДАНИЙ СУД (DEMO)'
    category: str = 'Демонстрація'
    procedural_context: str = 'Перша інстанція (вигадано)'
    verification_status: str = 'unverified'
    source_url: str = ''
    source_identifier: str = ''
    full_text: str = ''
    source: object = None

DEMO_CASES = [
 DemoDecision(-1,'DEMO-001','190','1','Особа шахрайським шляхом заволоділа коштами, обманула покупця під час продажу товару через банківську картку.','Штраф',date(2025,3,2)),
 DemoDecision(-2,'DEMO-002','190','1','Шахрай отримав гроші шляхом обману продавця, перевів кошти з банківської картки.','Повернення коштів',date(2025,4,11)),
 DemoDecision(-3,'DEMO-003','190','1','Через інтернет-магазин особа ошукала потерпілого, заволоділа чужими грошима.','Позбавлення волі умовно',date(2025,5,3)),
 DemoDecision(-4,'DEMO-004','130','1','Водій відмовився проходити огляд на стан алкогольного сп’яніння, зафіксовано відео з камери.','Штраф',date(2025,2,2)),
 DemoDecision(-5,'DEMO-005','130','1','Водійка не пройшла огляд на стан сп’яніння, була відмова від алкотесту.','Закрито',date(2025,2,9)),
 DemoDecision(-6,'DEMO-006','286','2','Водійка наїхала на пішохідку на переході, потерпіла отримала тяжкі тілесні ушкодження та вижила.','Три роки',date(2025,1,4)),
 DemoDecision(-7,'DEMO-007','286','2','Автомобіль збив пішохода на переході, є відео, встановлено тяжкі травми.','Два роки',date(2025,1,5)),
 DemoDecision(-8,'DEMO-008','185','1','Особа викрала телефон у власника, таємно забрала майно.','Штраф',date(2025,3,22)),
 DemoDecision(-9,'DEMO-009','368','1','Посадовець вимагав хабар, неправомірну вигоду у грошовій формі.','Позбавлення волі',date(2025,3,30)),
 DemoDecision(-10,'DEMO-010','309','1','Обвинувачений незаконно збував наркотичні речовини та психотропні препарати.','Позбавлення волі',date(2025,3,31)),
]
