"""Тести схеми даних та ORM-моделей Етапу 5 (багатолотові закупівлі та checkpoints)."""

from datetime import datetime, timezone
from decimal import Decimal
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from src.database.models import (
    Bid,
    CollectorCheckpoint,
    Company,
    Contract,
    Lot,
    ProcuringEntity,
    Tender,
)
from src.database.postgres import get_db_session, get_postgres_engine


def test_stage5_tables_and_columns_exist() -> None:
    """Перевірка наявності таблиць lots, collector_checkpoints та нових колонок."""
    engine = get_postgres_engine()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    assert "lots" in tables
    assert "collector_checkpoints" in tables

    tender_cols = {c["name"] for c in inspector.get_columns("tenders")}
    assert {"prozorro_uuid", "raw_data"}.issubset(tender_cols)

    bid_cols = {c["name"]: c for c in inspector.get_columns("bids")}
    assert "lot_id" in bid_cols
    assert bid_cols["prozorro_id"]["type"].length == 128

    contract_cols = {c["name"] for c in inspector.get_columns("contracts")}
    assert "lot_id" in contract_cols


def test_multi_lot_same_company_multiple_bids_allowed() -> None:
    """Перевірка, що одна компанія може подати ставки на декілька лотів одного тендера."""
    with get_db_session() as session:
        pe = ProcuringEntity(edrpou="88880001", name="[TEST-5.2] Замовник Лот")
        comp = Company(edrpou="88880002", name="[TEST-5.2] Постачальник Мультилот")
        session.add_all([pe, comp])
        session.flush()

        tender = Tender(
            prozorro_id="UA-TEST-ML-52-001",
            prozorro_uuid="aaaa1111bbbb2222cccc3333dddd4401",
            title="[TEST-5.2] Багатолотова закупівля",
            status="complete",
            expected_value=Decimal("500000.00"),
            date_created=datetime.now(timezone.utc),
            procuring_entity_id=pe.id,
            raw_data={"id": "aaaa1111bbbb2222cccc3333dddd4401", "lots": 2},
        )
        session.add(tender)
        session.flush()

        lot1 = Lot(
            tender_id=tender.id,
            prozorro_id="5e59c05607ec4ae296cce9b477c2e601",
            title="Лот 1",
            expected_value=Decimal("300000.00"),
        )
        lot2 = Lot(
            tender_id=tender.id,
            prozorro_id="5e59c05607ec4ae296cce9b477c2e602",
            title="Лот 2",
            expected_value=Decimal("200000.00"),
        )
        session.add_all([lot1, lot2])
        session.flush()

        # Довжина 32 + 1 + 32 = 65 символів (реальний формат bid_id:lot_id)
        bid_id_base = "6addb20a9e1c44bd8cfbdd3bb28bb801"
        b1 = Bid(
            prozorro_id=f"{bid_id_base}:{lot1.prozorro_id}",
            tender_id=tender.id,
            lot_id=lot1.id,
            company_id=comp.id,
            amount=Decimal("290000.00"),
            status="active",
            is_winner=True,
            submitted_at=datetime.now(timezone.utc),
        )
        b2 = Bid(
            prozorro_id=f"{bid_id_base}:{lot2.prozorro_id}",
            tender_id=tender.id,
            lot_id=lot2.id,
            company_id=comp.id,
            amount=Decimal("195000.00"),
            status="active",
            is_winner=False,
            submitted_at=datetime.now(timezone.utc),
        )
        session.add_all([b1, b2])
        session.flush()

        contract = Contract(
            prozorro_id="UA-TEST-ML-52-001-c1",
            tender_id=tender.id,
            lot_id=lot1.id,
            supplier_company_id=comp.id,
            procuring_entity_id=pe.id,
            amount=Decimal("290000.00"),
            status="active",
        )
        session.add(contract)
        session.flush()

        assert len(tender.lots) == 2
        assert len(tender.bids) == 2
        assert tender.contracts[0].lot_id == lot1.id

        # Очищення
        session.delete(contract)
        session.delete(tender)
        session.flush()
        session.delete(comp)
        session.delete(pe)


def test_lot_uniqueness_within_tender_enforced() -> None:
    """Перевірка обмеження унікальності (tender_id, prozorro_id) для лотів."""
    with get_db_session() as session:
        pe = ProcuringEntity(edrpou="88880003", name="[TEST-5.2] Замовник Дубль Лота")
        session.add(pe)
        session.flush()

        tender = Tender(
            prozorro_id="UA-TEST-ML-52-DUP",
            title="[TEST-5.2] Дубль лота",
            status="active",
            expected_value=Decimal("1000.00"),
            date_created=datetime.now(timezone.utc),
            procuring_entity_id=pe.id,
        )
        session.add(tender)
        session.flush()

        l1 = Lot(tender_id=tender.id, prozorro_id="dup_lot_uuid", title="Lot A")
        session.add(l1)
        session.flush()

        l2 = Lot(tender_id=tender.id, prozorro_id="dup_lot_uuid", title="Lot B")
        session.add(l2)
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

    with get_db_session() as session:
        t = session.query(Tender).filter_by(prozorro_id="UA-TEST-ML-52-DUP").first()
        if t:
            session.delete(t)
        pe_row = session.query(ProcuringEntity).filter_by(edrpou="88880003").first()
        if pe_row:
            session.delete(pe_row)


def test_checkpoint_model_crud() -> None:
    """Перевірка створення та оновлення моделі CollectorCheckpoint."""
    with get_db_session() as session:
        cp = CollectorCheckpoint(
            collector_name="test_stage5_cp",
            offset_token="1796737603.803.1.abc",
            total_collected=10,
            status="running",
        )
        session.add(cp)
        session.flush()

        loaded = session.query(CollectorCheckpoint).filter_by(collector_name="test_stage5_cp").first()
        assert loaded is not None
        assert loaded.offset_token == "1796737603.803.1.abc"
        assert loaded.total_collected == 10

        session.delete(loaded)
