"""Тести для схеми, ORM-моделей, зв'язків та ідемпотентності PostgreSQL."""

from datetime import datetime, timezone
from decimal import Decimal
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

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
from src.database.postgres import get_db_session, get_postgres_engine


# ------------------------------------------------------------------------------
# 1. Тести схеми даних (Schema verification)
# ------------------------------------------------------------------------------
def test_postgres_tables_exist() -> None:
    """Перевірка наявності всіх необхідних таблиць предметної області в PostgreSQL."""
    engine = get_postgres_engine()
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    expected_tables = {
        "addresses",
        "companies",
        "persons",
        "company_officers",
        "procuring_entities",
        "tenders",
        "bids",
        "contracts",
        "alembic_version",
    }
    assert expected_tables.issubset(set(tables)), f"Відсутні таблиці: {expected_tables - set(tables)}"


def test_postgres_primary_keys() -> None:
    """Перевірка наявності Primary Key для кожної таблиці схеми."""
    engine = get_postgres_engine()
    inspector = inspect(engine)

    for table in ["companies", "persons", "addresses", "tenders", "bids", "contracts", "procuring_entities"]:
        pk_constraint = inspector.get_pk_constraint(table)
        assert len(pk_constraint["constrained_columns"]) == 1
        assert "id" in pk_constraint["constrained_columns"]


def test_postgres_foreign_keys() -> None:
    """Перевірка наявності та коректності налаштування зовнішніх ключів (Foreign Keys)."""
    engine = get_postgres_engine()
    inspector = inspect(engine)

    # Bids FKs: tender_id -> tenders.id, company_id -> companies.id
    bid_fks = inspector.get_foreign_keys("bids")
    referred_tables = {fk["referred_table"] for fk in bid_fks}
    assert "tenders" in referred_tables
    assert "companies" in referred_tables

    # CompanyOfficers FKs: company_id -> companies.id, person_id -> persons.id
    officer_fks = inspector.get_foreign_keys("company_officers")
    officer_ref_tables = {fk["referred_table"] for fk in officer_fks}
    assert "companies" in officer_ref_tables
    assert "persons" in officer_ref_tables

    # Contracts FKs: tender_id, supplier_company_id, procuring_entity_id
    contract_fks = inspector.get_foreign_keys("contracts")
    contract_ref_tables = {fk["referred_table"] for fk in contract_fks}
    assert "tenders" in contract_ref_tables
    assert "companies" in contract_ref_tables
    assert "procuring_entities" in contract_ref_tables


# ------------------------------------------------------------------------------
# 2. Тести створення сутностей та ORM зв'язків
# ------------------------------------------------------------------------------
def test_company_address_relationship() -> None:
    """Перевірка створення компанії з адресою та навігації через ORM-зв'язок."""
    with get_db_session() as session:
        addr = Address(
            full_address="[TEST] м. Львів, вул. Городоцька, буд. 1",
            locality="Львів",
            region="Львівська область",
        )
        session.add(addr)
        session.flush()

        comp = Company(
            edrpou="99990001",
            name="[TEST] ТОВ Тест Буд Захід",
            legal_address_id=addr.id,
            status="active",
        )
        session.add(comp)
        session.flush()

        # Перевірка зв'язку
        assert comp.legal_address is not None
        assert comp.legal_address.locality == "Львів"
        assert comp in addr.companies

        # Очищення тестових записів
        session.delete(comp)
        session.delete(addr)


def test_person_company_officer_relationship() -> None:
    """Перевірка зв'язку фізичної особи з компанією через сутність CompanyOfficer."""
    with get_db_session() as session:
        comp = Company(
            edrpou="99990002",
            name="[TEST] ТОВ Тест Енерго",
            status="active",
        )
        person = Person(
            full_name="[TEST] Бондаренко Іван Петрович",
            tax_id="3100000001",
        )
        session.add_all([comp, person])
        session.flush()

        officer = CompanyOfficer(
            company_id=comp.id,
            person_id=person.id,
            role="director",
            is_active=True,
        )
        session.add(officer)
        session.flush()

        assert len(comp.officers) == 1
        assert comp.officers[0].person.full_name == "[TEST] Бондаренко Іван Петрович"
        assert len(person.officer_roles) == 1
        assert person.officer_roles[0].company.edrpou == "99990002"

        # Очищення
        session.delete(officer)
        session.delete(comp)
        session.delete(person)


def test_tender_bid_contract_flow() -> None:
    """Перевірка повного ланцюжка: Замовник -> Тендер -> Пропозиція -> Договір."""
    with get_db_session() as session:
        pe = ProcuringEntity(
            edrpou="99990003",
            name="[TEST] Управління освіти міста",
            kind="general",
        )
        comp = Company(
            edrpou="99990004",
            name="[TEST] ТОВ Шкільне Харчування",
        )
        session.add_all([pe, comp])
        session.flush()

        tender = Tender(
            prozorro_id="UA-TEST-FLOW-001",
            title="[TEST] Послуги гарячого харчування учнів",
            status="complete",
            expected_value=Decimal("150000.00"),
            date_created=datetime.now(timezone.utc),
            procuring_entity_id=pe.id,
        )
        session.add(tender)
        session.flush()

        bid = Bid(
            prozorro_id="BID-TEST-FLOW-001",
            tender_id=tender.id,
            company_id=comp.id,
            amount=Decimal("148000.00"),
            status="active",
            is_winner=True,
            submitted_at=datetime.now(timezone.utc),
        )
        session.add(bid)
        session.flush()

        contract = Contract(
            prozorro_id="UA-TEST-FLOW-001-c1",
            tender_id=tender.id,
            supplier_company_id=comp.id,
            procuring_entity_id=pe.id,
            amount=Decimal("148000.00"),
            status="active",
            date_signed=datetime.now(timezone.utc),
        )
        session.add(contract)
        session.flush()

        # Перевірка зв'язків
        assert len(tender.bids) == 1
        assert tender.bids[0].company.name == "[TEST] ТОВ Шкільне Харчування"
        assert len(tender.contracts) == 1
        assert tender.contracts[0].supplier.edrpou == "99990004"

        # Очищення
        session.delete(contract)
        session.delete(bid)
        session.delete(tender)
        session.delete(comp)
        session.delete(pe)


# ------------------------------------------------------------------------------
# 3. Тести ідемпотентності та унікальних обмежень
# ------------------------------------------------------------------------------
def test_company_edrpou_uniqueness_enforced() -> None:
    """Перевірка неможливості створення дубліката компанії за кодом ЄДРПОУ."""
    with get_db_session() as session:
        c1 = Company(edrpou="99990005", name="[TEST] Фірма 1")
        session.add(c1)
        session.flush()

        # Спроба вставити іншу компанію з тим самим ЄДРПОУ
        c2 = Company(edrpou="99990005", name="[TEST] Фірма Клон")
        session.add(c2)

        with pytest.raises(IntegrityError):
            session.flush()

        session.rollback()

    # Переконуємось, що стан чистий
    with get_db_session() as session:
        existing = session.query(Company).filter_by(edrpou="99990005").first()
        if existing:
            session.delete(existing)


def test_tender_prozorro_id_uniqueness_enforced() -> None:
    """Перевірка захисту від дублювання тендерів при повторному імпорті (Idempotent ingestion)."""
    with get_db_session() as session:
        pe = ProcuringEntity(edrpou="99990006", name="[TEST] Замовник Тест")
        session.add(pe)
        session.flush()

        t1 = Tender(
            prozorro_id="UA-TEST-DUP-001",
            title="[TEST] Оригінальний тендер",
            status="active.tendering",
            expected_value=Decimal("50000.00"),
            date_created=datetime.now(timezone.utc),
            procuring_entity_id=pe.id,
        )
        session.add(t1)
        session.flush()

        t2 = Tender(
            prozorro_id="UA-TEST-DUP-001",  # Той самий prozorro_id!
            title="[TEST] Спроба повторного завантаження",
            status="active.tendering",
            expected_value=Decimal("50000.00"),
            date_created=datetime.now(timezone.utc),
            procuring_entity_id=pe.id,
        )
        session.add(t2)

        with pytest.raises(IntegrityError):
            session.flush()

        session.rollback()

    # Очищення
    with get_db_session() as session:
        pe_record = session.query(ProcuringEntity).filter_by(edrpou="99990006").first()
        if pe_record:
            session.delete(pe_record)
