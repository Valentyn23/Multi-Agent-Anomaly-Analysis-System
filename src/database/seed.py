"""Синтетичний набір даних (Synthetic / Demo Dataset) для перевірки моделей.

УВАГА:
Усі дані в цьому модулі є СИНТЕТИЧНИМИ / ТЕСТОВИМИ ([SYNTHETIC / TEST DATA]).
Вони створені виключно для верифікації схеми реляційної бази даних PostgreSQL,
валідації ORM, перевірки цілісності зовнішніх ключів (Foreign Keys),
тестування графової проекції в Neo4j та виконання верифікаційних Cypher-запитів.
Ці дані НЕ є реальними кейсами Prozorro та НЕ використовуються як емпірична база для наукового аналізу.
"""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict

from sqlalchemy.orm import Session

from src.database.models import (
    Address,
    Bid,
    Company,
    CompanyOfficer,
    Contract,
    Person,
    ProcuringEntity,
    Tender,
)


def seed_synthetic_data(db_session: Session) -> Dict[str, int]:
    """Створює синтетичний тестовий набір даних у PostgreSQL.

    Склад синтетичного датасету:
    - 2 адреси (Addresses)
    - 2 замовники торгів (Procuring Entities)
    - 5 компаній-учасників (Companies)
    - 3 фізичні особи (Persons)
    - 4 зв'язки керівництва/власності (Company Officers)
    - 5 закупівель (Tenders)
    - 8 тендерних пропозицій (Bids)
    - 4 укладені договори (Contracts)

    Returns:
        Dict[str, int]: Кількість створених або актуалізованих записів кожного типу.
    """
    counts = {
        "addresses": 0,
        "procuring_entities": 0,
        "companies": 0,
        "persons": 0,
        "company_officers": 0,
        "tenders": 0,
        "bids": 0,
        "contracts": 0,
    }

    # --------------------------------------------------------------------------
    # 1. Адреси (2 об'єкти)
    # --------------------------------------------------------------------------
    addr1 = db_session.query(Address).filter_by(full_address="[SYNTHETIC] м. Київ, вул. Хрещатик, буд. 10").first()
    if not addr1:
        addr1 = Address(
            postal_code="01001",
            country_name="Україна",
            region="Київська область",
            locality="Київ",
            street_address="вул. Хрещатик, буд. 10",
            full_address="[SYNTHETIC] м. Київ, вул. Хрещатик, буд. 10",
        )
        db_session.add(addr1)
        db_session.flush()
    counts["addresses"] += 1

    addr2 = db_session.query(Address).filter_by(full_address="[SYNTHETIC] м. Харків, вул. Сумська, буд. 25").first()
    if not addr2:
        addr2 = Address(
            postal_code="61000",
            country_name="Україна",
            region="Харківська область",
            locality="Харків",
            street_address="вул. Сумська, буд. 25",
            full_address="[SYNTHETIC] м. Харків, вул. Сумська, буд. 25",
        )
        db_session.add(addr2)
        db_session.flush()
    counts["addresses"] += 1

    # --------------------------------------------------------------------------
    # 2. Замовники (2 організації)
    # --------------------------------------------------------------------------
    pe1 = db_session.query(ProcuringEntity).filter_by(edrpou="00037256").first()
    if not pe1:
        pe1 = ProcuringEntity(
            edrpou="00037256",
            name="[SYNTHETIC] Департамент регіонального розвитку та інфраструктури",
            kind="general",
            address_id=addr1.id,
        )
        db_session.add(pe1)
        db_session.flush()
    counts["procuring_entities"] += 1

    pe2 = db_session.query(ProcuringEntity).filter_by(edrpou="00085412").first()
    if not pe2:
        pe2 = ProcuringEntity(
            edrpou="00085412",
            name="[SYNTHETIC] КП Міська клінічна лікарня швидкої медичної допомоги",
            kind="special",
            address_id=addr2.id,
        )
        db_session.add(pe2)
        db_session.flush()
    counts["procuring_entities"] += 1

    # --------------------------------------------------------------------------
    # 3. Компанії (5 підприємств)
    # --------------------------------------------------------------------------
    cmp1 = db_session.query(Company).filter_by(edrpou="11111111").first()
    if not cmp1:
        cmp1 = Company(
            edrpou="11111111",
            name="[SYNTHETIC] ТОВ Альфа Буд Інвест",
            short_name="ТОВ Альфа Буд",
            legal_address_id=addr1.id,
            status="active",
        )
        db_session.add(cmp1)
        db_session.flush()
    counts["companies"] += 1

    cmp2 = db_session.query(Company).filter_by(edrpou="22222222").first()
    if not cmp2:
        cmp2 = Company(
            edrpou="22222222",
            name="[SYNTHETIC] ТОВ Бета Буд Комплекс",
            short_name="ТОВ Бета Буд",
            legal_address_id=addr1.id,  # Спільна адреса з Альфа Буд!
            status="active",
        )
        db_session.add(cmp2)
        db_session.flush()
    counts["companies"] += 1

    cmp3 = db_session.query(Company).filter_by(edrpou="33333333").first()
    if not cmp3:
        cmp3 = Company(
            edrpou="33333333",
            name="[SYNTHETIC] ТОВ Гамма Трейдинг",
            short_name="ТОВ Гамма",
            legal_address_id=addr2.id,
            status="active",
        )
        db_session.add(cmp3)
        db_session.flush()
    counts["companies"] += 1

    cmp4 = db_session.query(Company).filter_by(edrpou="44444444").first()
    if not cmp4:
        cmp4 = Company(
            edrpou="44444444",
            name="[SYNTHETIC] ТОВ Дельта Мед Постач",
            short_name="ТОВ Дельта Мед",
            legal_address_id=addr2.id,
            status="active",
        )
        db_session.add(cmp4)
        db_session.flush()
    counts["companies"] += 1

    cmp5 = db_session.query(Company).filter_by(edrpou="55555555").first()
    if not cmp5:
        cmp5 = Company(
            edrpou="55555555",
            name="[SYNTHETIC] ТОВ Епсилон Фарма",
            short_name="ТОВ Епсилон",
            legal_address_id=addr2.id,
            status="active",
        )
        db_session.add(cmp5)
        db_session.flush()
    counts["companies"] += 1

    # --------------------------------------------------------------------------
    # 4. Фізичні особи (3 особи)
    # --------------------------------------------------------------------------
    p1 = db_session.query(Person).filter_by(full_name="[SYNTHETIC] Мельник Олександр Васильович").first()
    if not p1:
        p1 = Person(
            full_name="[SYNTHETIC] Мельник Олександр Васильович",
            tax_id="2911111111",
        )
        db_session.add(p1)
        db_session.flush()
    counts["persons"] += 1

    p2 = db_session.query(Person).filter_by(full_name="[SYNTHETIC] Шевченко Ірина Петрівна").first()
    if not p2:
        p2 = Person(
            full_name="[SYNTHETIC] Шевченко Ірина Петрівна",
            tax_id="3022222222",
        )
        db_session.add(p2)
        db_session.flush()
    counts["persons"] += 1

    p3 = db_session.query(Person).filter_by(full_name="[SYNTHETIC] Коваленко Сергій Дмитрович").first()
    if not p3:
        p3 = Person(
            full_name="[SYNTHETIC] Коваленко Сергій Дмитрович",
            tax_id="2833333333",
        )
        db_session.add(p3)
        db_session.flush()
    counts["persons"] += 1

    # Посадові зв'язки (Person <-> Company)
    # Мельник О.В. — директор у Альфа Буд та засновник у Бета Буд (пряма афілійованість!)
    off1 = db_session.query(CompanyOfficer).filter_by(company_id=cmp1.id, person_id=p1.id, role="director").first()
    if not off1:
        off1 = CompanyOfficer(company_id=cmp1.id, person_id=p1.id, role="director", is_active=True)
        db_session.add(off1)
    counts["company_officers"] += 1

    off2 = db_session.query(CompanyOfficer).filter_by(company_id=cmp2.id, person_id=p1.id, role="founder").first()
    if not off2:
        off2 = CompanyOfficer(company_id=cmp2.id, person_id=p1.id, role="founder", is_active=True)
        db_session.add(off2)
    counts["company_officers"] += 1

    off3 = db_session.query(CompanyOfficer).filter_by(company_id=cmp2.id, person_id=p2.id, role="director").first()
    if not off3:
        off3 = CompanyOfficer(company_id=cmp2.id, person_id=p2.id, role="director", is_active=True)
        db_session.add(off3)
    counts["company_officers"] += 1

    off4 = db_session.query(CompanyOfficer).filter_by(company_id=cmp4.id, person_id=p3.id, role="director").first()
    if not off4:
        off4 = CompanyOfficer(company_id=cmp4.id, person_id=p3.id, role="director", is_active=True)
        db_session.add(off4)
    counts["company_officers"] += 1

    db_session.flush()

    # --------------------------------------------------------------------------
    # 5. Закупівлі / Тендери (5 тендерів)
    # --------------------------------------------------------------------------
    t1 = db_session.query(Tender).filter_by(prozorro_id="UA-TEST-2024-01-0001").first()
    if not t1:
        t1 = Tender(
            prozorro_id="UA-TEST-2024-01-0001",
            title="[SYNTHETIC] Капітальний ремонт дорожнього покриття",
            description="Синтетичний тендер на ремонт дорожнього полотна",
            status="complete",
            procurement_method="open",
            tender_type="aboveThresholdUA",
            expected_value=Decimal("1000000.00"),
            currency="UAH",
            cpv_code="45233142-6",
            cpv_name="Ремонт доріг",
            date_created=datetime(2024, 1, 15, 10, 0, tzinfo=timezone.utc),
            tender_start_date=datetime(2024, 1, 16, 9, 0, tzinfo=timezone.utc),
            tender_end_date=datetime(2024, 2, 1, 18, 0, tzinfo=timezone.utc),
            procuring_entity_id=pe1.id,
        )
        db_session.add(t1)
        db_session.flush()
    counts["tenders"] += 1

    t2 = db_session.query(Tender).filter_by(prozorro_id="UA-TEST-2024-02-0002").first()
    if not t2:
        t2 = Tender(
            prozorro_id="UA-TEST-2024-02-0002",
            title="[SYNTHETIC] Реконструкція фасаду будівлі гімназії",
            description="Синтетичний тендер на термомодернізацію фасаду",
            status="complete",
            procurement_method="open",
            tender_type="aboveThresholdUA",
            expected_value=Decimal("750000.00"),
            currency="UAH",
            cpv_code="45453000-7",
            cpv_name="Капітальний ремонт і реставрація",
            date_created=datetime(2024, 2, 10, 11, 0, tzinfo=timezone.utc),
            tender_start_date=datetime(2024, 2, 11, 9, 0, tzinfo=timezone.utc),
            tender_end_date=datetime(2024, 2, 28, 18, 0, tzinfo=timezone.utc),
            procuring_entity_id=pe1.id,
        )
        db_session.add(t2)
        db_session.flush()
    counts["tenders"] += 1

    t3 = db_session.query(Tender).filter_by(prozorro_id="UA-TEST-2024-03-0003").first()
    if not t3:
        t3 = Tender(
            prozorro_id="UA-TEST-2024-03-0003",
            title="[SYNTHETIC] Поточний ремонт інженерних мереж",
            description="Синтетичний тендер на ремонт систем теплопостачання",
            status="active.tendering",
            procurement_method="open",
            tender_type="belowThreshold",
            expected_value=Decimal("500000.00"),
            currency="UAH",
            cpv_code="45330000-9",
            cpv_name="Водопровідні та санітарно-технічні роботи",
            date_created=datetime(2024, 3, 5, 9, 30, tzinfo=timezone.utc),
            tender_start_date=datetime(2024, 3, 6, 9, 0, tzinfo=timezone.utc),
            tender_end_date=datetime(2024, 3, 20, 18, 0, tzinfo=timezone.utc),
            procuring_entity_id=pe1.id,
        )
        db_session.add(t3)
        db_session.flush()
    counts["tenders"] += 1

    t4 = db_session.query(Tender).filter_by(prozorro_id="UA-TEST-2024-04-0004").first()
    if not t4:
        t4 = Tender(
            prozorro_id="UA-TEST-2024-04-0004",
            title="[SYNTHETIC] Закупівля медичного обладнання для діагностики",
            description="Синтетичний тендер на закупівлю ультразвукового діагностичного апарату",
            status="complete",
            procurement_method="open",
            tender_type="aboveThresholdUA",
            expected_value=Decimal("2500000.00"),
            currency="UAH",
            cpv_code="33100000-1",
            cpv_name="Медичне обладнання",
            date_created=datetime(2024, 4, 1, 14, 0, tzinfo=timezone.utc),
            tender_start_date=datetime(2024, 4, 2, 9, 0, tzinfo=timezone.utc),
            tender_end_date=datetime(2024, 4, 20, 18, 0, tzinfo=timezone.utc),
            procuring_entity_id=pe2.id,
        )
        db_session.add(t4)
        db_session.flush()
    counts["tenders"] += 1

    t5 = db_session.query(Tender).filter_by(prozorro_id="UA-TEST-2024-05-0005").first()
    if not t5:
        t5 = Tender(
            prozorro_id="UA-TEST-2024-05-0005",
            title="[SYNTHETIC] Постачання фармацевтичних препаратів",
            description="Синтетичний тендер на закупівлю лікарських засобів",
            status="complete",
            procurement_method="open",
            tender_type="aboveThresholdUA",
            expected_value=Decimal("800000.00"),
            currency="UAH",
            cpv_code="33600000-6",
            cpv_name="Фармацевтична продукція",
            date_created=datetime(2024, 5, 2, 10, 15, tzinfo=timezone.utc),
            tender_start_date=datetime(2024, 5, 3, 9, 0, tzinfo=timezone.utc),
            tender_end_date=datetime(2024, 5, 18, 18, 0, tzinfo=timezone.utc),
            procuring_entity_id=pe2.id,
        )
        db_session.add(t5)
        db_session.flush()
    counts["tenders"] += 1

    # --------------------------------------------------------------------------
    # 6. Тендерні пропозиції (8 Bids)
    # --------------------------------------------------------------------------
    # t1: Альфа Буд (переможець) + Бета Буд (картельна пара)
    b1 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0001").first()
    if not b1:
        b1 = Bid(
            prozorro_id="BID-TEST-0001",
            tender_id=t1.id,
            company_id=cmp1.id,
            amount=Decimal("980000.00"),
            currency="UAH",
            status="active",
            is_winner=True,
            submitted_at=datetime(2024, 1, 28, 14, 10, tzinfo=timezone.utc),
        )
        db_session.add(b1)
    counts["bids"] += 1

    b2 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0002").first()
    if not b2:
        b2 = Bid(
            prozorro_id="BID-TEST-0002",
            tender_id=t1.id,
            company_id=cmp2.id,
            amount=Decimal("995000.00"),
            currency="UAH",
            status="active",
            is_winner=False,
            # Подання через 4 хвилини після першого учасника!
            submitted_at=datetime(2024, 1, 28, 14, 14, tzinfo=timezone.utc),
        )
        db_session.add(b2)
    counts["bids"] += 1

    # t2: Альфа Буд + Бета Буд (тут перемагає Бета Буд — взаємна ротація переможців!)
    b3 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0003").first()
    if not b3:
        b3 = Bid(
            prozorro_id="BID-TEST-0003",
            tender_id=t2.id,
            company_id=cmp1.id,
            amount=Decimal("740000.00"),
            currency="UAH",
            status="active",
            is_winner=False,
            submitted_at=datetime(2024, 2, 20, 16, 2, tzinfo=timezone.utc),
        )
        db_session.add(b3)
    counts["bids"] += 1

    b4 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0004").first()
    if not b4:
        b4 = Bid(
            prozorro_id="BID-TEST-0004",
            tender_id=t2.id,
            company_id=cmp2.id,
            amount=Decimal("720000.00"),
            currency="UAH",
            status="active",
            is_winner=True,
            submitted_at=datetime(2024, 2, 20, 16, 5, tzinfo=timezone.utc),
        )
        db_session.add(b4)
    counts["bids"] += 1

    # t3: Альфа Буд + Гамма Трейдинг
    b5 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0005").first()
    if not b5:
        b5 = Bid(
            prozorro_id="BID-TEST-0005",
            tender_id=t3.id,
            company_id=cmp1.id,
            amount=Decimal("490000.00"),
            currency="UAH",
            status="active",
            is_winner=False,
            submitted_at=datetime(2024, 3, 15, 12, 0, tzinfo=timezone.utc),
        )
        db_session.add(b5)
    counts["bids"] += 1

    b6 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0006").first()
    if not b6:
        b6 = Bid(
            prozorro_id="BID-TEST-0006",
            tender_id=t3.id,
            company_id=cmp3.id,
            amount=Decimal("485000.00"),
            currency="UAH",
            status="active",
            is_winner=False,
            submitted_at=datetime(2024, 3, 15, 15, 30, tzinfo=timezone.utc),
        )
        db_session.add(b6)
    counts["bids"] += 1

    # t4: Дельта Мед
    b7 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0007").first()
    if not b7:
        b7 = Bid(
            prozorro_id="BID-TEST-0007",
            tender_id=t4.id,
            company_id=cmp4.id,
            amount=Decimal("2450000.00"),
            currency="UAH",
            status="active",
            is_winner=True,
            submitted_at=datetime(2024, 4, 15, 11, 20, tzinfo=timezone.utc),
        )
        db_session.add(b7)
    counts["bids"] += 1

    # t5: Епсилон Фарма
    b8 = db_session.query(Bid).filter_by(prozorro_id="BID-TEST-0008").first()
    if not b8:
        b8 = Bid(
            prozorro_id="BID-TEST-0008",
            tender_id=t5.id,
            company_id=cmp5.id,
            amount=Decimal("780000.00"),
            currency="UAH",
            status="active",
            is_winner=True,
            submitted_at=datetime(2024, 5, 10, 16, 45, tzinfo=timezone.utc),
        )
        db_session.add(b8)
    counts["bids"] += 1

    db_session.flush()

    # --------------------------------------------------------------------------
    # 7. Договори (4 Contracts)
    # --------------------------------------------------------------------------
    ct1 = db_session.query(Contract).filter_by(prozorro_id="UA-TEST-2024-01-0001-c1").first()
    if not ct1:
        ct1 = Contract(
            prozorro_id="UA-TEST-2024-01-0001-c1",
            contract_number="12/24",
            tender_id=t1.id,
            supplier_company_id=cmp1.id,
            procuring_entity_id=pe1.id,
            amount=Decimal("980000.00"),
            currency="UAH",
            status="active",
            date_signed=datetime(2024, 2, 5, 12, 0, tzinfo=timezone.utc),
        )
        db_session.add(ct1)
    counts["contracts"] += 1

    ct2 = db_session.query(Contract).filter_by(prozorro_id="UA-TEST-2024-02-0002-c1").first()
    if not ct2:
        ct2 = Contract(
            prozorro_id="UA-TEST-2024-02-0002-c1",
            contract_number="18/24",
            tender_id=t2.id,
            supplier_company_id=cmp2.id,
            procuring_entity_id=pe1.id,
            amount=Decimal("720000.00"),
            currency="UAH",
            status="active",
            date_signed=datetime(2024, 3, 2, 14, 0, tzinfo=timezone.utc),
        )
        db_session.add(ct2)
    counts["contracts"] += 1

    ct3 = db_session.query(Contract).filter_by(prozorro_id="UA-TEST-2024-04-0004-c1").first()
    if not ct3:
        ct3 = Contract(
            prozorro_id="UA-TEST-2024-04-0004-c1",
            contract_number="MD-04",
            tender_id=t4.id,
            supplier_company_id=cmp4.id,
            procuring_entity_id=pe2.id,
            amount=Decimal("2450000.00"),
            currency="UAH",
            status="active",
            date_signed=datetime(2024, 4, 25, 10, 30, tzinfo=timezone.utc),
        )
        db_session.add(ct3)
    counts["contracts"] += 1

    ct4 = db_session.query(Contract).filter_by(prozorro_id="UA-TEST-2024-05-0005-c1").first()
    if not ct4:
        ct4 = Contract(
            prozorro_id="UA-TEST-2024-05-0005-c1",
            contract_number="PH-05",
            tender_id=t5.id,
            supplier_company_id=cmp5.id,
            procuring_entity_id=pe2.id,
            amount=Decimal("780000.00"),
            currency="UAH",
            status="active",
            date_signed=datetime(2024, 5, 22, 11, 0, tzinfo=timezone.utc),
        )
        db_session.add(ct4)
    counts["contracts"] += 1

    db_session.commit()
    return counts


def run_full_seed_and_projection() -> Dict[str, Any]:
    """Виконує повний цикл ініціалізації синтетичного датасету:

    1. Налаштування constraints та indexes у Neo4j.
    2. Посів (seed) синтетичних даних у PostgreSQL.
    3. Графова проекція даних з PostgreSQL у Neo4j.

    Returns:
        Dict[str, Any]: Зведені результати налаштування та завантаження.
    """
    from src.database.neo4j import get_neo4j_session
    from src.database.neo4j_schema import setup_neo4j_schema
    from src.database.graph_projection import project_postgres_to_neo4j
    from src.database.postgres import get_db_session

    # 1. Ініціалізація схеми Neo4j
    schema_info = setup_neo4j_schema()

    # 2. Посів у PostgreSQL
    with get_db_session() as db_session:
        pg_stats = seed_synthetic_data(db_session)

    # 3. Графова проекція у Neo4j
    with get_db_session() as db_session:
        with get_neo4j_session() as neo4j_session:
            graph_stats = project_postgres_to_neo4j(db_session, neo4j_session)

    return {
        "neo4j_schema": schema_info,
        "postgres_seeded": pg_stats,
        "neo4j_projected": graph_stats,
    }

