"""Модуль аналітичної проекції реляційних даних PostgreSQL у граф Neo4j.

Реалізує архітектурний принцип:
PostgreSQL = єдине джерело істини (Single Source of Truth)
Neo4j = аналітична графова проекція для аналізу мережевих топологій,
        виявлення аномальних коаліцій та розрахунку метрик Graph Data Science (GDS).

Усі операції синхронізації використовують конструкцію MERGE для гарантування повної ідемпотентності.
"""

from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, List, Tuple
from sqlalchemy.orm import Session
from neo4j import Session as Neo4jSession

from src.database.models import (
    Address,
    Bid,
    Company,
    CompanyOfficer,
    Contract,
    Lot,
    Person,
    ProcuringEntity,
    Tender,
)


def project_postgres_to_neo4j(db_session: Session, neo4j_session: Neo4jSession) -> Dict[str, int]:
    """Виконує ідемпотентне проєктування сутностей та зв'язків з PostgreSQL у Neo4j.

    Args:
        db_session: Активна транзакційна сесія SQLAlchemy до PostgreSQL.
        neo4j_session: Активна сесія Neo4j.

    Returns:
        Dict[str, int]: Статистика кількості спроєктованих сутностей.
    """
    stats = {
        "addresses": 0,
        "procuring_entities": 0,
        "companies": 0,
        "persons": 0,
        "company_officers": 0,
        "tenders": 0,
        "lots": 0,
        "bids": 0,
        "contracts": 0,
        "same_contacts": 0,
    }

    # 1. Проєктування адрес (:Address)
    addresses = db_session.query(Address).all()
    for addr in addresses:
        neo4j_session.run(
            """
            MERGE (a:Address {address_id: $address_id})
            SET a.full_address = $full_address,
                a.postal_code = $postal_code,
                a.region = $region,
                a.locality = $locality
            """,
            address_id=addr.id,
            full_address=addr.full_address,
            postal_code=addr.postal_code,
            region=addr.region,
            locality=addr.locality,
        )
        stats["addresses"] += 1

    # 2. Проєктування замовників (:ProcuringEntity) та їхніх адрес
    procuring_entities = db_session.query(ProcuringEntity).all()
    for pe in procuring_entities:
        neo4j_session.run(
            """
            MERGE (e:ProcuringEntity {edrpou: $edrpou})
            SET e.id = $id,
                e.name = $name,
                e.kind = $kind
            """,
            edrpou=pe.edrpou,
            id=pe.id,
            name=pe.name,
            kind=pe.kind,
        )
        if pe.address_id:
            neo4j_session.run(
                """
                MATCH (e:ProcuringEntity {edrpou: $edrpou})
                MATCH (a:Address {address_id: $address_id})
                MERGE (e)-[:LOCATED_AT]->(a)
                """,
                edrpou=pe.edrpou,
                address_id=pe.address_id,
            )
        stats["procuring_entities"] += 1

    # 3. Проєктування компаній (:Company) та їхніх юридичних адрес
    companies = db_session.query(Company).all()
    by_phone: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    by_email: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for cmp in companies:
        neo4j_session.run(
            """
            MERGE (c:Company {edrpou: $edrpou})
            SET c.id = $id,
                c.name = $name,
                c.short_name = $short_name,
                c.status = $status,
                c.contact_phone = $contact_phone,
                c.contact_email = $contact_email
            """,
            edrpou=cmp.edrpou,
            id=cmp.id,
            name=cmp.name,
            short_name=cmp.short_name,
            status=cmp.status,
            contact_phone=cmp.contact_phone,
            contact_email=cmp.contact_email,
        )
        if cmp.contact_phone:
            by_phone[cmp.contact_phone].append((cmp.id, cmp.edrpou))
        if cmp.contact_email:
            by_email[cmp.contact_email].append((cmp.id, cmp.edrpou))
        if cmp.legal_address_id:
            neo4j_session.run(
                """
                MATCH (c:Company {edrpou: $edrpou})
                MATCH (a:Address {address_id: $address_id})
                MERGE (c)-[:LOCATED_AT]->(a)
                """,
                edrpou=cmp.edrpou,
                address_id=cmp.legal_address_id,
            )
        stats["companies"] += 1

    # 4. Проєктування фізичних осіб (:Person)
    persons = db_session.query(Person).all()
    for p in persons:
        neo4j_session.run(
            """
            MERGE (person:Person {person_id: $person_id})
            SET person.full_name = $full_name,
                person.tax_id = $tax_id
            """,
            person_id=p.id,
            full_name=p.full_name,
            tax_id=p.tax_id,
        )
        stats["persons"] += 1

    # 5. Проєктування посадових зв'язків (:Person)-[:DIRECTS | :OWNS]->(:Company)
    officers = db_session.query(CompanyOfficer).all()
    for off in officers:
        neo4j_session.run(
            """
            MATCH (person:Person {person_id: $person_id})
            MATCH (c:Company {edrpou: $edrpou})
            MERGE (person)-[r:DIRECTS {role: $role}]->(c)
            SET r.is_active = $is_active
            """,
            person_id=off.person_id,
            edrpou=off.company.edrpou,
            role=off.role,
            is_active=off.is_active,
        )
        stats["company_officers"] += 1

    # 6. Проєктування тендерів (:Tender) та зв'язку (:ProcuringEntity)-[:ANNOUNCED]->(:Tender)
    tenders = db_session.query(Tender).all()
    for t in tenders:
        neo4j_session.run(
            """
            MERGE (tender:Tender {prozorro_id: $prozorro_id})
            SET tender.id = $id,
                tender.title = $title,
                tender.status = $status,
                tender.procurement_method = $procurement_method,
                tender.expected_value = $expected_value,
                tender.currency = $currency,
                tender.cpv_code = $cpv_code,
                tender.date_created = $date_created
            """,
            prozorro_id=t.prozorro_id,
            id=t.id,
            title=t.title,
            status=t.status,
            procurement_method=t.procurement_method,
            expected_value=float(t.expected_value),
            currency=t.currency,
            cpv_code=t.cpv_code,
            date_created=t.date_created.isoformat(),
        )
        neo4j_session.run(
            """
            MATCH (pe:ProcuringEntity {edrpou: $edrpou})
            MATCH (tender:Tender {prozorro_id: $prozorro_id})
            MERGE (pe)-[:ANNOUNCED]->(tender)
            """,
            edrpou=t.procuring_entity.edrpou,
            prozorro_id=t.prozorro_id,
        )
        stats["tenders"] += 1

    # 6.1. Проєктування лотів (:Lot)-[:PART_OF]->(:Tender)
    lots = db_session.query(Lot).all()
    for lot in lots:
        neo4j_session.run(
            """
            MERGE (l:Lot {prozorro_id: $prozorro_id})
            SET l.id = $id,
                l.title = $title,
                l.status = $status,
                l.expected_value = $expected_value,
                l.currency = $currency
            WITH l
            MATCH (t:Tender {prozorro_id: $tender_prozorro_id})
            MERGE (l)-[:PART_OF]->(t)
            """,
            prozorro_id=lot.prozorro_id,
            id=lot.id,
            title=lot.title,
            status=lot.status,
            expected_value=float(lot.expected_value) if lot.expected_value is not None else None,
            currency=lot.currency,
            tender_prozorro_id=lot.tender.prozorro_id,
        )
        stats["lots"] += 1

    # 7. Проєктування участі в торгах (:Company)-[:PARTICIPATED_IN]->(:Tender) та [:BID_ON_LOT]->(:Lot)
    bids = db_session.query(Bid).all()
    for b in bids:
        lot_p_id = b.lot.prozorro_id if b.lot else None
        neo4j_session.run(
            """
            MATCH (c:Company {edrpou: $edrpou})
            MATCH (t:Tender {prozorro_id: $prozorro_id})
            MERGE (c)-[part:PARTICIPATED_IN {bid_prozorro_id: $bid_prozorro_id}]->(t)
            SET part.amount = $amount,
                part.currency = $currency,
                part.status = $status,
                part.is_winner = $is_winner,
                part.submitted_at = $submitted_at,
                part.lot_prozorro_id = $lot_prozorro_id
            """,
            edrpou=b.company.edrpou,
            prozorro_id=b.tender.prozorro_id,
            bid_prozorro_id=b.prozorro_id,
            amount=float(b.amount),
            currency=b.currency,
            status=b.status,
            is_winner=b.is_winner,
            submitted_at=b.submitted_at.isoformat(),
            lot_prozorro_id=lot_p_id,
        )
        if lot_p_id:
            neo4j_session.run(
                """
                MATCH (c:Company {edrpou: $edrpou})
                MATCH (l:Lot {prozorro_id: $lot_prozorro_id})
                MERGE (c)-[bl:BID_ON_LOT {bid_prozorro_id: $bid_prozorro_id}]->(l)
                SET bl.amount = $amount,
                    bl.currency = $currency,
                    bl.status = $status,
                    bl.is_winner = $is_winner,
                    bl.submitted_at = $submitted_at
                """,
                edrpou=b.company.edrpou,
                lot_prozorro_id=lot_p_id,
                bid_prozorro_id=b.prozorro_id,
                amount=float(b.amount),
                currency=b.currency,
                status=b.status,
                is_winner=b.is_winner,
                submitted_at=b.submitted_at.isoformat(),
            )
        stats["bids"] += 1

    # 8. Проєктування перемог (:Company)-[:WON]->(:Tender) та [:WON_LOT]->(:Lot)
    contracts = db_session.query(Contract).all()
    for ct in contracts:
        ct_lot_id = ct.lot.prozorro_id if ct.lot else None
        neo4j_session.run(
            """
            MATCH (c:Company {edrpou: $edrpou})
            MATCH (t:Tender {prozorro_id: $prozorro_id})
            MERGE (c)-[won:WON {contract_prozorro_id: $contract_prozorro_id}]->(t)
            SET won.amount = $amount,
                won.currency = $currency,
                won.status = $status,
                won.date_signed = $date_signed,
                won.lot_prozorro_id = $lot_prozorro_id
            """,
            edrpou=ct.supplier.edrpou,
            prozorro_id=ct.tender.prozorro_id,
            contract_prozorro_id=ct.prozorro_id,
            amount=float(ct.amount),
            currency=ct.currency,
            status=ct.status,
            date_signed=ct.date_signed.isoformat() if ct.date_signed else None,
            lot_prozorro_id=ct_lot_id,
        )
        if ct_lot_id:
            neo4j_session.run(
                """
                MATCH (c:Company {edrpou: $edrpou})
                MATCH (l:Lot {prozorro_id: $lot_prozorro_id})
                MERGE (c)-[wl:WON_LOT {contract_prozorro_id: $contract_prozorro_id}]->(l)
                SET wl.amount = $amount,
                    wl.currency = $currency,
                    wl.status = $status,
                    wl.date_signed = $date_signed
                """,
                edrpou=ct.supplier.edrpou,
                lot_prozorro_id=ct_lot_id,
                contract_prozorro_id=ct.prozorro_id,
                amount=float(ct.amount),
                currency=ct.currency,
                status=ct.status,
                date_signed=ct.date_signed.isoformat() if ct.date_signed else None,
            )
        stats["contracts"] += 1

    # 9. Проєктування прямих контактних зв'язків (:Company)-[:SAME_CONTACT]->(:Company)
    for contact_type, buckets in (("telephone", by_phone), ("email", by_email)):
        for contact_val, group in buckets.items():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda x: x[0])
            for (_id_a, edrpou_a), (_id_b, edrpou_b) in combinations(ordered, 2):
                neo4j_session.run(
                    """
                    MATCH (c1:Company {edrpou: $edrpou_a})
                    MATCH (c2:Company {edrpou: $edrpou_b})
                    MERGE (c1)-[r:SAME_CONTACT {contact_type: $contact_type, contact_value: $contact_value}]->(c2)
                    """,
                    edrpou_a=edrpou_a,
                    edrpou_b=edrpou_b,
                    contact_type=contact_type,
                    contact_value=contact_val,
                )
                stats["same_contacts"] += 1

    return stats
