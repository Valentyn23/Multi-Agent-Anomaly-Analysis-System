"""Ідемпотентний мапер розібраних сутностей Prozorro в ORM-моделі PostgreSQL."""

import logging
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from src.database.models.address import Address
from src.database.models.bid import Bid
from src.database.models.company import Company
from src.database.models.company_officer import CompanyOfficer
from src.database.models.contract import Contract
from src.database.models.lot import Lot
from src.database.models.person import Person
from src.database.models.procuring_entity import ProcuringEntity
from src.database.models.tender import Tender

logger = logging.getLogger(__name__)


class EntityMapper:
    """Зберігає розібрану закупівлю в PostgreSQL з гарантією ідемпотентності (upsert)."""

    @classmethod
    def get_or_create_address(
        cls,
        session: Session,
        address_dict: Optional[Dict[str, Any]],
    ) -> Optional[int]:
        if not address_dict or not address_dict.get("full_address"):
            return None

        full_addr = address_dict["full_address"]
        address = session.execute(
            select(Address).where(Address.full_address == full_addr)
        ).scalars().first()

        if address:
            for field in ("postal_code", "region", "locality", "street_address"):
                if not getattr(address, field) and address_dict.get(field):
                    setattr(address, field, address_dict[field])
            session.flush()
            return address.id

        address = Address(
            postal_code=address_dict.get("postal_code"),
            country_name=address_dict.get("country_name") or "Україна",
            region=address_dict.get("region"),
            locality=address_dict.get("locality"),
            street_address=address_dict.get("street_address"),
            full_address=full_addr,
        )
        session.add(address)
        session.flush()
        return address.id

    @classmethod
    def upsert_procuring_entity(cls, session: Session, pe_dict: Dict[str, Any]) -> int:
        edrpou = pe_dict["edrpou"]
        address_id = cls.get_or_create_address(session, pe_dict.get("address"))
        pe = session.execute(
            select(ProcuringEntity).where(ProcuringEntity.edrpou == edrpou)
        ).scalars().first()

        if pe:
            if pe_dict.get("name") and len(pe_dict["name"]) > len(pe.name):
                pe.name = pe_dict["name"]
            if pe_dict.get("kind") and not pe.kind:
                pe.kind = pe_dict["kind"]
            if address_id and not pe.address_id:
                pe.address_id = address_id
            session.flush()
            return pe.id

        pe = ProcuringEntity(
            edrpou=edrpou,
            name=pe_dict.get("name") or "Невідомий замовник",
            kind=pe_dict.get("kind"),
            address_id=address_id,
        )
        session.add(pe)
        session.flush()
        return pe.id

    @classmethod
    def upsert_contact_person(cls, session: Session, company_id: int, contact_name: Optional[str]) -> None:
        """Ідемпотентно зберігає контактну особу з Prozorro (`contactPoint.name`) як `contact_person`."""
        if not contact_name or not isinstance(contact_name, str):
            return
        clean_name = contact_name.strip()[:256]
        if len(clean_name) < 3:
            return
        person = session.execute(
            select(Person).where(Person.full_name == clean_name)
        ).scalars().first()
        if person is None:
            person = Person(full_name=clean_name)
            session.add(person)
            session.flush()
        existing_link = session.execute(
            select(CompanyOfficer).where(
                CompanyOfficer.company_id == company_id,
                CompanyOfficer.person_id == person.id,
                CompanyOfficer.role == "contact_person",
            )
        ).scalars().first()
        if existing_link is None:
            session.add(
                CompanyOfficer(
                    company_id=company_id,
                    person_id=person.id,
                    role="contact_person",
                    is_active=True,
                )
            )
            session.flush()

    @classmethod
    def upsert_company(cls, session: Session, company_dict: Dict[str, Any]) -> int:
        edrpou = company_dict["edrpou"]
        address_id = cls.get_or_create_address(session, company_dict.get("address"))
        company = session.execute(
            select(Company).where(Company.edrpou == edrpou)
        ).scalars().first()

        name = company_dict.get("name") or "Учасник торгів"
        contact_name = company_dict.get("contact_name")
        contact_phone = company_dict.get("contact_phone")
        contact_email = company_dict.get("contact_email")
        if company:
            if len(name) > len(company.name):
                company.name = name
            if address_id and not company.legal_address_id:
                company.legal_address_id = address_id
            if contact_phone and not company.contact_phone:
                company.contact_phone = contact_phone
            if contact_email and not company.contact_email:
                company.contact_email = contact_email
            session.flush()
            cls.upsert_contact_person(session, company.id, contact_name)
            return company.id

        company = Company(
            edrpou=edrpou,
            name=name,
            status="active",
            legal_address_id=address_id,
            contact_phone=contact_phone,
            contact_email=contact_email,
        )
        session.add(company)
        session.flush()
        cls.upsert_contact_person(session, company.id, contact_name)
        return company.id

    @classmethod
    def upsert_tender(
        cls,
        session: Session,
        tender_dict: Dict[str, Any],
        procuring_entity_id: int,
    ) -> Tuple[Tender, bool]:
        prozorro_id = tender_dict["prozorro_id"]
        prozorro_uuid = tender_dict.get("prozorro_uuid")

        filters = [Tender.prozorro_id == prozorro_id]
        if prozorro_uuid:
            filters.append(Tender.prozorro_uuid == prozorro_uuid)

        tender = session.execute(select(Tender).where(or_(*filters))).scalars().first()
        is_update = tender is not None

        if tender:
            tender.title = tender_dict.get("title") or tender.title
            tender.description = tender_dict.get("description", tender.description)
            tender.status = tender_dict.get("status") or tender.status
            tender.procurement_method = tender_dict.get("procurement_method", tender.procurement_method)
            tender.tender_type = tender_dict.get("tender_type", tender.tender_type)
            tender.expected_value = tender_dict.get("expected_value", tender.expected_value)
            tender.currency = tender_dict.get("currency", tender.currency)
            tender.cpv_code = tender_dict.get("cpv_code", tender.cpv_code)
            tender.cpv_name = tender_dict.get("cpv_name", tender.cpv_name)
            tender.date_modified = tender_dict.get("date_modified", tender.date_modified)
            tender.tender_start_date = tender_dict.get("tender_start_date", tender.tender_start_date)
            tender.tender_end_date = tender_dict.get("tender_end_date", tender.tender_end_date)
            if prozorro_uuid and not tender.prozorro_uuid:
                tender.prozorro_uuid = prozorro_uuid
            if tender_dict.get("raw_data") is not None:
                tender.raw_data = tender_dict["raw_data"]
        else:
            tender = Tender(
                prozorro_id=prozorro_id,
                prozorro_uuid=prozorro_uuid,
                title=tender_dict.get("title") or "Без назви",
                description=tender_dict.get("description"),
                status=tender_dict.get("status") or "unknown",
                procurement_method=tender_dict.get("procurement_method"),
                tender_type=tender_dict.get("tender_type"),
                expected_value=tender_dict["expected_value"],
                currency=tender_dict.get("currency") or "UAH",
                cpv_code=tender_dict.get("cpv_code"),
                cpv_name=tender_dict.get("cpv_name"),
                procuring_entity_id=procuring_entity_id,
                date_created=tender_dict["date_created"],
                date_modified=tender_dict.get("date_modified"),
                tender_start_date=tender_dict.get("tender_start_date"),
                tender_end_date=tender_dict.get("tender_end_date"),
                raw_data=tender_dict.get("raw_data"),
            )
            session.add(tender)

        session.flush()
        return tender, is_update

    @classmethod
    def save_parsed_tender(cls, session: Session, parsed_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Зберігає закупівлю з усіма пов'язаними сутностями у межах поточної транзакції."""
        pe_id = cls.upsert_procuring_entity(session, parsed_payload["procuring_entity"])
        tender, is_update = cls.upsert_tender(session, parsed_payload["tender"], pe_id)

        # Лоти
        lot_map: Dict[str, int] = {}
        for lot_dict in parsed_payload.get("lots", []):
            lot_uuid = lot_dict["prozorro_id"]
            db_lot = session.execute(
                select(Lot).where(Lot.tender_id == tender.id, Lot.prozorro_id == lot_uuid)
            ).scalars().first()

            if db_lot:
                db_lot.title = lot_dict.get("title") or db_lot.title
                db_lot.description = lot_dict.get("description", db_lot.description)
                db_lot.status = lot_dict.get("status") or db_lot.status
                db_lot.expected_value = lot_dict.get("expected_value", db_lot.expected_value)
                db_lot.currency = lot_dict.get("currency") or db_lot.currency
            else:
                db_lot = Lot(
                    tender_id=tender.id,
                    prozorro_id=lot_uuid,
                    title=lot_dict.get("title") or "Лот",
                    description=lot_dict.get("description"),
                    status=lot_dict.get("status") or "active",
                    expected_value=lot_dict.get("expected_value"),
                    currency=lot_dict.get("currency") or tender.currency,
                )
                session.add(db_lot)

            session.flush()
            lot_map[lot_uuid] = db_lot.id

        # Пропозиції (Bids)
        bids_saved = 0
        for bid_dict in parsed_payload.get("bids", []):
            company_id = cls.upsert_company(session, bid_dict["company"])
            lot_db_id = lot_map.get(bid_dict["lot_prozorro_id"]) if bid_dict.get("lot_prozorro_id") else None

            db_bid = session.execute(
                select(Bid).where(Bid.prozorro_id == bid_dict["prozorro_id"])
            ).scalars().first()

            if db_bid:
                db_bid.amount = bid_dict["amount"]
                db_bid.currency = bid_dict["currency"]
                db_bid.status = bid_dict["status"]
                db_bid.is_winner = bid_dict["is_winner"]
                db_bid.submitted_at = bid_dict["submitted_at"]
                if lot_db_id is not None:
                    db_bid.lot_id = lot_db_id
            else:
                db_bid = Bid(
                    prozorro_id=bid_dict["prozorro_id"],
                    tender_id=tender.id,
                    lot_id=lot_db_id,
                    company_id=company_id,
                    amount=bid_dict["amount"],
                    currency=bid_dict["currency"],
                    status=bid_dict["status"],
                    is_winner=bid_dict["is_winner"],
                    submitted_at=bid_dict["submitted_at"],
                )
                session.add(db_bid)

            session.flush()
            bids_saved += 1

        # Договори (Contracts)
        contracts_saved = 0
        for ct_dict in parsed_payload.get("contracts", []):
            supplier_id = cls.upsert_company(session, ct_dict["supplier"])
            ct_lot_id = lot_map.get(ct_dict["lot_prozorro_id"]) if ct_dict.get("lot_prozorro_id") else None

            db_contract = session.execute(
                select(Contract).where(Contract.prozorro_id == ct_dict["prozorro_id"])
            ).scalars().first()

            if db_contract:
                db_contract.contract_number = ct_dict.get("contract_number", db_contract.contract_number)
                db_contract.amount = ct_dict["amount"]
                db_contract.currency = ct_dict["currency"]
                db_contract.status = ct_dict["status"]
                db_contract.date_signed = ct_dict.get("date_signed", db_contract.date_signed)
                db_contract.date_start = ct_dict.get("date_start", db_contract.date_start)
                db_contract.date_end = ct_dict.get("date_end", db_contract.date_end)
                if ct_lot_id is not None:
                    db_contract.lot_id = ct_lot_id
            else:
                db_contract = Contract(
                    prozorro_id=ct_dict["prozorro_id"],
                    contract_number=ct_dict.get("contract_number"),
                    tender_id=tender.id,
                    lot_id=ct_lot_id,
                    supplier_company_id=supplier_id,
                    procuring_entity_id=pe_id,
                    amount=ct_dict["amount"],
                    currency=ct_dict["currency"],
                    status=ct_dict["status"],
                    date_signed=ct_dict.get("date_signed"),
                    date_start=ct_dict.get("date_start"),
                    date_end=ct_dict.get("date_end"),
                )
                session.add(db_contract)

            session.flush()
            contracts_saved += 1

        return {
            "tender_id": tender.id,
            "prozorro_id": tender.prozorro_id,
            "prozorro_uuid": tender.prozorro_uuid,
            "is_update": is_update,
            "lots_count": len(lot_map),
            "bids_count": bids_saved,
            "contracts_count": contracts_saved,
        }
