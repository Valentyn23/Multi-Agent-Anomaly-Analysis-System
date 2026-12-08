"""Детермінована побудова предметного контексту Prozorro, текстових обґрунтувань і аргументації Mesa.

Усі текстові пояснення формуються виключно алгоритмічно в Python на основі
фактичних записів PostgreSQL та метрик аналізу (без використання LLM / генеративного AI).
"""

from collections import defaultdict
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from src.database.models import (
    Address,
    Bid,
    Company,
    CompanyFeatures,
    CompanyOfficer,
    CompanyPairFeatures,
    Contract,
    Lot,
    Person,
    ProcuringEntity,
    Tender,
)

FEATURE_LABELS_UA: Dict[str, str] = {
    "total_participations": "кількість участей у закупівлях",
    "total_wins": "кількість перемог",
    "win_rate": "частка перемог",
    "avg_competitors": "середня кількість конкурентів",
    "avg_tender_participants": "середня кількість учасників у торгах",
    "repeat_co_participation_rate": "повторюваність спільних партнерів",
    "co_bidding_neighbors_count": "кількість унікальних партнерів по торгах",
    "degree_centrality": "центральність у мережі торгів",
    "pagerank": "мережева впливовість (PageRank)",
    "co_participation_count": "кількість спільних закупівель пари",
    "co_participation_rate": "частка спільних закупівель (Jaccard)",
    "avg_bid_price_diff_pct": "різниця цінових пропозицій (%)",
    "common_neighbors_count": "кількість спільних партнерів у мережі",
    "shared_contact_count": "спільні контактні дані (телефон/email)",
    "sync_bid_count": "синхронне подання ставок (≤ 15 хв)",
}

METHOD_LABELS_UA: Dict[str, str] = {
    "open": "відкриті торги",
    "selective": "конкурентний відбір",
    "limited": "прямий договір / переговорна",
}

STATUS_LABELS_UA: Dict[str, str] = {
    "complete": "завершено",
    "active.tendering": "подання пропозицій",
    "active.qualification": "кваліфікація",
    "active.awarded": "визначено переможця",
    "unsuccessful": "не відбулась",
    "cancelled": "скасовано",
}

ROLE_LABELS_UA: Dict[str, str] = {
    "director": "керівник",
    "founder": "засновник",
    "beneficiary": "бенефіціар",
    "signatory": "підписант",
    "contact_person": "контактна особа (Prozorro)",
}


def format_money(amount: Optional[float | Decimal], currency: str = "UAH") -> str:
    """Форматує грошову суму у читабельний вигляд (наприклад, `1 250 000.00 UAH`)."""
    if amount is None:
        return "—"
    val = float(amount)
    formatted = f"{val:,.2f}".replace(",", " ")
    return f"{formatted} {currency}"


def _format_date(dt: Any) -> str:
    if dt is None:
        return "—"
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d")
    return str(dt)[:10]


def _load_company_affiliations(session: Session, company_id: int) -> Dict[str, Any]:
    """Збирає юридичну адресу, керівників та збіги адрес/осіб з іншими компаніями."""
    comp = session.get(Company, int(company_id))
    if comp is None:
        return {
            "address": None,
            "officers": [],
            "shared_address_companies": [],
            "shared_officer_companies": [],
        }

    addr_text: Optional[str] = None
    shared_addr_companies: List[str] = []
    if comp.legal_address_id is not None:
        addr_obj = session.get(Address, comp.legal_address_id)
        if addr_obj is not None:
            addr_text = addr_obj.full_address
        peers = session.execute(
            select(Company.name, Company.edrpou)
            .where(Company.legal_address_id == comp.legal_address_id, Company.id != comp.id)
            .limit(10)
        ).all()
        shared_addr_companies = [f"{name} (ЄДРПОУ {edrpou})" for name, edrpou in peers]

    officer_rows = session.execute(
        select(CompanyOfficer.person_id, CompanyOfficer.role, Person.full_name)
        .join(Person, CompanyOfficer.person_id == Person.id)
        .where(CompanyOfficer.company_id == comp.id)
    ).all()
    officers = [
        {
            "person_id": pid,
            "full_name": full_name,
            "role": ROLE_LABELS_UA.get(role, role),
        }
        for pid, role, full_name in officer_rows
    ]

    shared_officer_links: List[Dict[str, str]] = []
    person_ids = [o["person_id"] for o in officers]
    if person_ids:
        other_officers = session.execute(
            select(Person.full_name, Company.name, Company.edrpou, CompanyOfficer.role)
            .join(CompanyOfficer, CompanyOfficer.person_id == Person.id)
            .join(Company, CompanyOfficer.company_id == Company.id)
            .where(CompanyOfficer.person_id.in_(person_ids), CompanyOfficer.company_id != comp.id)
            .limit(15)
        ).all()
        for full_name, cname, cedrpou, role in other_officers:
            shared_officer_links.append(
                {
                    "person_name": full_name,
                    "company_label": f"{cname} (ЄДРПОУ {cedrpou})",
                    "role": ROLE_LABELS_UA.get(role, role),
                }
            )

    shared_contact_links: List[Dict[str, str]] = []
    if comp.contact_phone:
        phone_peers = session.execute(
            select(Company.name, Company.edrpou)
            .where(Company.contact_phone == comp.contact_phone, Company.id != comp.id)
            .limit(10)
        ).all()
        for cname, cedrpou in phone_peers:
            shared_contact_links.append(
                {
                    "contact_type": "телефон",
                    "contact_value": comp.contact_phone,
                    "company_label": f"{cname} (ЄДРПОУ {cedrpou})",
                }
            )
    if comp.contact_email:
        email_peers = session.execute(
            select(Company.name, Company.edrpou)
            .where(Company.contact_email == comp.contact_email, Company.id != comp.id)
            .limit(10)
        ).all()
        for cname, cedrpou in email_peers:
            shared_contact_links.append(
                {
                    "contact_type": "email",
                    "contact_value": comp.contact_email,
                    "company_label": f"{cname} (ЄДРПОУ {cedrpou})",
                }
            )

    return {
        "address": addr_text,
        "officers": officers,
        "contact_phone": comp.contact_phone,
        "contact_email": comp.contact_email,
        "shared_address_companies": shared_addr_companies,
        "shared_officer_companies": shared_officer_links,
        "shared_contact_companies": shared_contact_links,
    }


def fetch_company_procurement_context(session: Session, company_id: int) -> Dict[str, Any]:
    """Збирає реальний контекст закупівель, ставок, договорів, партнерів та афілійованості компанії."""
    comp = session.get(Company, int(company_id))
    if comp is None:
        return {
            "is_synthetic": False,
            "entity_type": "company",
            "found": False,
            "tenders": [],
            "partners": [],
            "affiliations": {},
            "features": {},
        }

    affiliations = _load_company_affiliations(session, comp.id)
    cf = session.execute(
        select(CompanyFeatures).where(CompanyFeatures.company_id == comp.id)
    ).scalars().first()
    features_dict = (
        {
            "total_participations": int(cf.total_participations),
            "total_wins": int(cf.total_wins),
            "win_rate": round(float(cf.win_rate), 4),
            "avg_competitors": round(float(cf.avg_competitors), 2),
            "avg_tender_participants": round(float(cf.avg_tender_participants), 2),
            "repeat_co_participation_rate": round(float(cf.repeat_co_participation_rate), 4),
            "co_bidding_neighbors_count": int(cf.co_bidding_neighbors_count),
        }
        if cf is not None
        else {}
    )

    # Партнери зі спільних торгів
    pair_rows = session.execute(
        select(CompanyPairFeatures)
        .where(or_(CompanyPairFeatures.company_a_id == comp.id, CompanyPairFeatures.company_b_id == comp.id))
        .order_by(CompanyPairFeatures.co_participation_count.desc())
        .limit(8)
    ).scalars().all()
    partner_ids = [
        (p.company_b_id if p.company_a_id == comp.id else p.company_a_id)
        for p in pair_rows
    ]
    partner_companies = (
        {
            c.id: (c.name, c.edrpou)
            for c in session.execute(select(Company).where(Company.id.in_(partner_ids))).scalars().all()
        }
        if partner_ids
        else {}
    )
    partners: List[Dict[str, Any]] = []
    for p in pair_rows:
        other_id = p.company_b_id if p.company_a_id == comp.id else p.company_a_id
        other_name, other_edrpou = partner_companies.get(other_id, (f"Компанія #{other_id}", "—"))
        partners.append(
            {
                "company_id": other_id,
                "name": other_name,
                "edrpou": other_edrpou,
                "co_participation_count": int(p.co_participation_count),
                "co_participation_rate": round(float(p.co_participation_rate), 3),
                "avg_bid_price_diff_pct": round(float(p.avg_bid_price_diff_pct), 2),
            }
        )

    # Збираємо ставки та контракти компанії по кожному (tender_id, lot_id)
    contest_records: Dict[Tuple[int, Optional[int]], Dict[str, Any]] = {}

    bid_rows = session.execute(
        select(Bid, Tender, ProcuringEntity, Lot)
        .join(Tender, Bid.tender_id == Tender.id)
        .join(ProcuringEntity, Tender.procuring_entity_id == ProcuringEntity.id)
        .outerjoin(Lot, Bid.lot_id == Lot.id)
        .where(Bid.company_id == comp.id)
        .order_by(Tender.date_created.desc())
        .limit(30)
    ).all()

    for bid, tender, pe, lot in bid_rows:
        key = (tender.id, bid.lot_id)
        exp_val = lot.expected_value if (lot is not None and lot.expected_value is not None) else tender.expected_value
        exp_cur = lot.currency if (lot is not None and lot.expected_value is not None) else tender.currency
        contest_records[key] = {
            "tender_id": tender.id,
            "prozorro_id": tender.prozorro_id,
            "title": tender.title,
            "lot_title": lot.title if lot is not None else None,
            "cpv_code": tender.cpv_code or "—",
            "cpv_name": tender.cpv_name or "",
            "date_created": _format_date(tender.date_created),
            "status": STATUS_LABELS_UA.get(tender.status, tender.status),
            "procurement_method": METHOD_LABELS_UA.get(tender.procurement_method or "", tender.procurement_method or "—"),
            "procuring_entity_name": pe.name,
            "procuring_entity_edrpou": pe.edrpou,
            "expected_value": float(exp_val) if exp_val is not None else None,
            "expected_value_fmt": format_money(exp_val, exp_cur),
            "currency": exp_cur,
            "bid_amount": float(bid.amount),
            "bid_amount_fmt": format_money(bid.amount, bid.currency),
            "is_winner": bool(bid.is_winner),
            "contract_amount": None,
            "contract_amount_fmt": "—",
            "contract_status": None,
            "participation_kind": "Ставка в торгах",
        }

    contract_rows = session.execute(
        select(Contract, Tender, ProcuringEntity, Lot)
        .join(Tender, Contract.tender_id == Tender.id)
        .join(ProcuringEntity, Tender.procuring_entity_id == ProcuringEntity.id)
        .outerjoin(Lot, Contract.lot_id == Lot.id)
        .where(Contract.supplier_company_id == comp.id)
        .order_by(Tender.date_created.desc())
        .limit(30)
    ).all()

    for contract, tender, pe, lot in contract_rows:
        key = (tender.id, contract.lot_id)
        if key in contest_records:
            contest_records[key]["contract_amount"] = float(contract.amount)
            contest_records[key]["contract_amount_fmt"] = format_money(contract.amount, contract.currency)
            contest_records[key]["contract_status"] = contract.status
            contest_records[key]["is_winner"] = True
        else:
            # Також перевіряємо запис на рівні безлотного тендера (lot_id is None)
            alt_key = (tender.id, None)
            if alt_key in contest_records and contest_records[alt_key]["contract_amount"] is None:
                contest_records[alt_key]["contract_amount"] = float(contract.amount)
                contest_records[alt_key]["contract_amount_fmt"] = format_money(contract.amount, contract.currency)
                contest_records[alt_key]["contract_status"] = contract.status
                contest_records[alt_key]["is_winner"] = True
                continue

            exp_val = lot.expected_value if (lot is not None and lot.expected_value is not None) else tender.expected_value
            exp_cur = lot.currency if (lot is not None and lot.expected_value is not None) else tender.currency
            contest_records[key] = {
                "tender_id": tender.id,
                "prozorro_id": tender.prozorro_id,
                "title": tender.title,
                "lot_title": lot.title if lot is not None else None,
                "cpv_code": tender.cpv_code or "—",
                "cpv_name": tender.cpv_name or "",
                "date_created": _format_date(tender.date_created),
                "status": STATUS_LABELS_UA.get(tender.status, tender.status),
                "procurement_method": METHOD_LABELS_UA.get(tender.procurement_method or "", tender.procurement_method or "—"),
                "procuring_entity_name": pe.name,
                "procuring_entity_edrpou": pe.edrpou,
                "expected_value": float(exp_val) if exp_val is not None else None,
                "expected_value_fmt": format_money(exp_val, exp_cur),
                "currency": exp_cur,
                "bid_amount": None,
                "bid_amount_fmt": "Прямий договір",
                "is_winner": True,
                "contract_amount": float(contract.amount),
                "contract_amount_fmt": format_money(contract.amount, contract.currency),
                "contract_status": contract.status,
                "participation_kind": "Прямий договір",
            }

    tenders_list = sorted(contest_records.values(), key=lambda x: x["date_created"], reverse=True)
    return {
        "is_synthetic": False,
        "entity_type": "company",
        "found": True,
        "company_name": comp.name,
        "company_short_name": comp.short_name,
        "company_edrpou": comp.edrpou,
        "company_status": comp.status,
        "features": features_dict,
        "affiliations": affiliations,
        "partners": partners,
        "tenders": tenders_list,
    }


def fetch_pair_procurement_context(
    session: Session,
    company_a_id: int,
    company_b_id: int,
) -> Dict[str, Any]:
    """Збирає спільні закупівлі пари компаній із порівнянням ставок, переможців та афілійованості."""
    a_id, b_id = sorted((int(company_a_id), int(company_b_id)))
    comp_a = session.get(Company, a_id)
    comp_b = session.get(Company, b_id)
    if comp_a is None or comp_b is None:
        return {
            "is_synthetic": False,
            "entity_type": "company_pair",
            "found": False,
            "shared_tenders": [],
            "affiliations": {},
            "pair_features": {},
        }

    # Перевірка прямої афілійованості між двома компаніями
    addr_a_obj = session.get(Address, comp_a.legal_address_id) if comp_a.legal_address_id is not None else None
    addr_b_obj = session.get(Address, comp_b.legal_address_id) if comp_b.legal_address_id is not None else None
    shared_address: Optional[str] = None
    if comp_a.legal_address_id is not None and comp_a.legal_address_id == comp_b.legal_address_id:
        shared_address = addr_a_obj.full_address if addr_a_obj is not None else "Спільна юридична адреса"

    officers_a = {
        pid: (full_name, role)
        for pid, full_name, role in session.execute(
            select(CompanyOfficer.person_id, Person.full_name, CompanyOfficer.role)
            .join(Person, CompanyOfficer.person_id == Person.id)
            .where(CompanyOfficer.company_id == a_id)
        ).all()
    }
    officers_b = {
        pid: (full_name, role)
        for pid, full_name, role in session.execute(
            select(CompanyOfficer.person_id, Person.full_name, CompanyOfficer.role)
            .join(Person, CompanyOfficer.person_id == Person.id)
            .where(CompanyOfficer.company_id == b_id)
        ).all()
    }
    common_person_ids = sorted(set(officers_a.keys()) & set(officers_b.keys()))
    shared_officers = [
        f"{officers_a[pid][0]} ({ROLE_LABELS_UA.get(officers_a[pid][1], officers_a[pid][1])} / {ROLE_LABELS_UA.get(officers_b[pid][1], officers_b[pid][1])})"
        for pid in common_person_ids
    ]

    shared_contacts: List[str] = []
    if comp_a.contact_phone and comp_b.contact_phone and comp_a.contact_phone == comp_b.contact_phone:
        shared_contacts.append(f"телефон {comp_a.contact_phone}")
    if comp_a.contact_email and comp_b.contact_email and comp_a.contact_email == comp_b.contact_email:
        shared_contacts.append(f"email {comp_a.contact_email}")

    pf = session.execute(
        select(CompanyPairFeatures).where(
            CompanyPairFeatures.company_a_id == a_id,
            CompanyPairFeatures.company_b_id == b_id,
        )
    ).scalars().first()
    pair_features_dict = (
        {
            "co_participation_count": int(pf.co_participation_count),
            "co_participation_rate": round(float(pf.co_participation_rate), 4),
            "avg_shared_participants": round(float(pf.avg_shared_participants), 2),
            "avg_bid_price_diff_pct": round(float(pf.avg_bid_price_diff_pct), 2),
            "win_share_a_in_shared": round(float(pf.win_share_a_in_shared), 4),
            "win_share_b_in_shared": round(float(pf.win_share_b_in_shared), 4),
            "common_neighbors_count": int(pf.common_neighbors_count),
            "shared_contact_count": int(getattr(pf, "shared_contact_count", 0) or 0),
            "sync_bid_count": int(getattr(pf, "sync_bid_count", 0) or 0),
        }
        if pf is not None
        else {}
    )

    # Завантажуємо ставки обох компаній і знаходимо спільні (tender_id, lot_id)
    both_bids = session.execute(
        select(Bid, Tender, ProcuringEntity, Lot)
        .join(Tender, Bid.tender_id == Tender.id)
        .join(ProcuringEntity, Tender.procuring_entity_id == ProcuringEntity.id)
        .outerjoin(Lot, Bid.lot_id == Lot.id)
        .where(Bid.company_id.in_([a_id, b_id]))
    ).all()

    by_contest: Dict[Tuple[int, Optional[int]], Dict[str, Any]] = defaultdict(lambda: {"bids": {}})
    for bid, tender, pe, lot in both_bids:
        ckey = (tender.id, bid.lot_id)
        entry = by_contest[ckey]
        entry["tender"] = tender
        entry["pe"] = pe
        entry["lot"] = lot
        existing = entry["bids"].get(bid.company_id)
        if existing is None or float(bid.amount) < float(existing.amount):
            entry["bids"][bid.company_id] = bid

    shared_tender_ids = {
        ckey[0] for ckey, data in by_contest.items() if a_id in data["bids"] and b_id in data["bids"]
    }
    contracts_map: Dict[Tuple[int, Optional[int]], Contract] = {}
    if shared_tender_ids:
        for ctr in session.execute(
            select(Contract).where(Contract.tender_id.in_(shared_tender_ids))
        ).scalars().all():
            contracts_map[(ctr.tender_id, ctr.lot_id)] = ctr

    shared_tenders: List[Dict[str, Any]] = []
    for ckey, data in by_contest.items():
        if a_id not in data["bids"] or b_id not in data["bids"]:
            continue
        tender: Tender = data["tender"]
        pe: ProcuringEntity = data["pe"]
        lot: Optional[Lot] = data["lot"]
        bid_a: Bid = data["bids"][a_id]
        bid_b: Bid = data["bids"][b_id]

        val_a = float(bid_a.amount)
        val_b = float(bid_b.amount)
        denom = max(val_a, val_b)
        diff_pct = round(abs(val_a - val_b) / denom * 100.0, 2) if denom > 0 else 0.0

        ctr = contracts_map.get(ckey) or contracts_map.get((tender.id, None))
        if bid_a.is_winner or (ctr is not None and ctr.supplier_company_id == a_id):
            winner_label = f"Перемогла компанія A ({comp_a.edrpou})"
        elif bid_b.is_winner or (ctr is not None and ctr.supplier_company_id == b_id):
            winner_label = f"Перемогла компанія B ({comp_b.edrpou})"
        elif ctr is not None:
            winner_label = "Інший учасник"
        else:
            winner_label = "Не визначено"

        exp_val = lot.expected_value if (lot is not None and lot.expected_value is not None) else tender.expected_value
        exp_cur = lot.currency if (lot is not None and lot.expected_value is not None) else tender.currency
        bid_time_diff_min: Optional[float] = None
        if bid_a.submitted_at is not None and bid_b.submitted_at is not None:
            bid_time_diff_min = round(abs((bid_a.submitted_at - bid_b.submitted_at).total_seconds()) / 60.0, 1)
        is_sync_bid = bid_time_diff_min is not None and bid_time_diff_min <= 15.0

        shared_tenders.append(
            {
                "tender_id": tender.id,
                "prozorro_id": tender.prozorro_id,
                "title": tender.title,
                "lot_title": lot.title if lot is not None else None,
                "cpv_code": tender.cpv_code or "—",
                "date_created": _format_date(tender.date_created),
                "status": STATUS_LABELS_UA.get(tender.status, tender.status),
                "procurement_method": METHOD_LABELS_UA.get(tender.procurement_method or "", tender.procurement_method or "—"),
                "procuring_entity_name": pe.name,
                "procuring_entity_edrpou": pe.edrpou,
                "expected_value_fmt": format_money(exp_val, exp_cur),
                "bid_a_amount": val_a,
                "bid_a_fmt": format_money(val_a, bid_a.currency),
                "bid_b_amount": val_b,
                "bid_b_fmt": format_money(val_b, bid_b.currency),
                "price_diff_pct": diff_pct,
                "bid_time_diff_minutes": bid_time_diff_min,
                "is_sync_bid": is_sync_bid,
                "winner_label": winner_label,
                "contract_amount_fmt": format_money(ctr.amount, ctr.currency) if ctr is not None else "—",
            }
        )

    shared_tenders.sort(key=lambda x: x["date_created"], reverse=True)
    return {
        "is_synthetic": False,
        "entity_type": "company_pair",
        "found": True,
        "company_a_name": comp_a.name,
        "company_a_edrpou": comp_a.edrpou,
        "company_b_name": comp_b.name,
        "company_b_edrpou": comp_b.edrpou,
        "company_a_profile": {
            "name": comp_a.name,
            "edrpou": comp_a.edrpou,
            "status": comp_a.status,
            "contact_phone": comp_a.contact_phone,
            "contact_email": comp_a.contact_email,
            "address": addr_a_obj.full_address if addr_a_obj is not None else None,
            "officers": [
                f"{fname} ({ROLE_LABELS_UA.get(role, role)})"
                for fname, role in officers_a.values()
            ],
        },
        "company_b_profile": {
            "name": comp_b.name,
            "edrpou": comp_b.edrpou,
            "status": comp_b.status,
            "contact_phone": comp_b.contact_phone,
            "contact_email": comp_b.contact_email,
            "address": addr_b_obj.full_address if addr_b_obj is not None else None,
            "officers": [
                f"{fname} ({ROLE_LABELS_UA.get(role, role)})"
                for fname, role in officers_b.values()
            ],
        },
        "pair_features": pair_features_dict,
        "affiliations": {
            "shared_address": shared_address,
            "shared_officers": shared_officers,
            "shared_contacts": shared_contacts,
        },
        "shared_tenders": shared_tenders,
    }


def _extract_top_deviating_features(entity_row: Dict[str, Any]) -> List[str]:
    """Збирає людські назви найбільш відхилених ознак із деталей агентів/детекторів."""
    found: List[str] = []
    breakdown = entity_row.get("detector_breakdown") or {}
    for det_data in breakdown.values():
        details = det_data.get("details") or {}
        top_feats = details.get("top_deviating_features") or {}
        if isinstance(top_feats, dict):
            for fname in top_feats.keys():
                ua = FEATURE_LABELS_UA.get(fname, fname)
                if ua not in found:
                    found.append(ua)
        exceeded = details.get("exceeded_features") or []
        if isinstance(exceeded, list):
            for fname in exceeded:
                ua = FEATURE_LABELS_UA.get(fname, fname)
                if ua not in found:
                    found.append(ua)
    return found[:4]


def build_human_explanation(
    entity_row: Dict[str, Any],
    procurement_context: Dict[str, Any],
) -> Dict[str, Any]:
    """Формує зрозуміле текстове обґрунтування українською мовою без сухого технічного жаргону."""
    risk = str(entity_row.get("risk_level", "insufficient_data"))
    entity_type = str(entity_row.get("entity_type", "company"))
    is_synth = bool(procurement_context.get("is_synthetic"))

    headlines = {
        "high": "Високий пріоритет для експертної перевірки: зафіксовано суттєві індикатори нетипової активності.",
        "medium": "Помірний рівень ризику: виявлено окремі відхилення, які варто додатково переглянути.",
        "low": "Типовий профіль учасника: вагомих індикаторів підозрілої поведінки на наявних даних не виявлено.",
        "insufficient_data": "Недостатньо історії участей для впевненої оцінки — потрібні додаткові торги.",
    }
    headline = headlines.get(risk, headlines["insufficient_data"])

    key_reasons: List[str] = []
    summary_parts: List[str] = []

    if entity_type == "company":
        feats = procurement_context.get("features") or {}
        tenders = procurement_context.get("tenders") or []
        partners = procurement_context.get("partners") or []
        aff = procurement_context.get("affiliations") or {}

        n_part = feats.get("total_participations")
        n_wins = feats.get("total_wins")
        win_rate = feats.get("win_rate")
        avg_comp = feats.get("avg_competitors")
        repeat_rate = feats.get("repeat_co_participation_rate")

        if n_part is not None:
            win_pct = int(round(float(win_rate or 0.0) * 100))
            summary_parts.append(
                f"Компанія взяла участь у {n_part} закупівлях/лотах і перемогла у {n_wins} з них ({win_pct}%), "
                f"середня кількість конкурентів на торгах — {avg_comp:.1f}."
            )
            if n_part >= 2 and (win_rate or 0.0) >= 0.75:
                key_reasons.append(
                    f"Аномально висока частка перемог: {n_wins} із {n_part} ({win_pct}%)."
                )
            if n_part >= 2 and (avg_comp or 0.0) <= 1.2:
                key_reasons.append(
                    f"Низька конкуренція в закупівлях компанії (у середньому {avg_comp:.1f} конкурента)."
                )
            if (repeat_rate or 0.0) >= 0.5 and n_part >= 2:
                key_reasons.append(
                    f"Висока повторюваність участі з одними й тими самими партнерами ({int(round(float(repeat_rate) * 100))}%)."
                )
        elif is_synth:
            summary_parts.append(
                "Профіль оцінено в межах ізольованого демонстраційного стенда [SYNTHETIC BENCHMARK] на основі змодельованих ознак активності."
            )

        if partners:
            top_p = partners[0]
            summary_parts.append(
                f"Найчастіший партнер по спільних торгах — {top_p['name']} (ЄДРПОУ {top_p['edrpou']}): "
                f"{top_p['co_participation_count']} спільних торгів."
            )
            if top_p["co_participation_count"] >= 2:
                price_note = (
                    f", середня різниця цін лише {top_p['avg_bid_price_diff_pct']:.2f}%"
                    if top_p["avg_bid_price_diff_pct"] <= 3.0
                    else f" (середня різниця цін {top_p['avg_bid_price_diff_pct']:.2f}%)"
                )
                key_reasons.append(
                    f"Повторювана спільна участь із {top_p['name']} у {top_p['co_participation_count']} торгах{price_note}."
                )

        if aff.get("shared_address_companies"):
            peers_str = ", ".join(aff["shared_address_companies"][:3])
            key_reasons.append(
                f"Спільна юридична адреса ({aff.get('address') or 'збіг в БД'}) з іншими учасниками: {peers_str}."
            )
        if aff.get("shared_officer_companies"):
            first_link = aff["shared_officer_companies"][0]
            key_reasons.append(
                f"Спільний керівник / пов'язана особа ({first_link['person_name']}) із компанією {first_link['company_label']}."
            )
        if aff.get("shared_contact_companies"):
            first_c = aff["shared_contact_companies"][0]
            key_reasons.append(
                f"Спільні контактні дані ({first_c['contact_type']} {first_c['contact_value']}) з учасником {first_c['company_label']}."
            )

        if tenders:
            first_t = tenders[0]
            summary_parts.append(
                f"У базі Prozorro зафіксовано {len(tenders)} закупівель/договорів компанії, зокрема: "
                f"«{first_t['title'][:95]}» ({first_t['prozorro_id']}, замовник — {first_t['procuring_entity_name'][:70]})."
            )

    else:
        # Пара компаній
        pf = procurement_context.get("pair_features") or {}
        shared_tenders = procurement_context.get("shared_tenders") or []
        aff = procurement_context.get("affiliations") or {}
        name_a = procurement_context.get("company_a_name", "Компанія A")
        name_b = procurement_context.get("company_b_name", "Компанія B")

        if pf:
            co_cnt = pf.get("co_participation_count", 0)
            co_rate_pct = int(round(float(pf.get("co_participation_rate", 0.0)) * 100))
            diff_pct = float(pf.get("avg_bid_price_diff_pct", 0.0))
            win_a_pct = int(round(float(pf.get("win_share_a_in_shared", 0.0)) * 100))
            win_b_pct = int(round(float(pf.get("win_share_b_in_shared", 0.0)) * 100))

            summary_parts.append(
                f"Компанії «{name_a}» та «{name_b}» разом брали участь у {co_cnt} закупівлях "
                f"(перетин історії участей — {co_rate_pct}%). Середня різниця між їхніми ставками склала {diff_pct:.2f}%, "
                f"розподіл перемог у спільних торгах: {win_a_pct}% / {win_b_pct}%."
            )
            if co_cnt >= 2:
                key_reasons.append(
                    f"Повторювана спільна участь у {co_cnt} конкурсах (індекс перетину {co_rate_pct}%)."
                )
            if diff_pct <= 3.0 and co_cnt >= 1:
                key_reasons.append(
                    f"Незвично близькі цінові пропозиції у спільних торгах — середня різниця становить {diff_pct:.2f}%."
                )
            if (win_a_pct > 0 and win_b_pct > 0 and (win_a_pct + win_b_pct) >= 80) or (win_a_pct >= 80 or win_b_pct >= 80):
                key_reasons.append(
                    f"Характерний розподіл перемог між учасниками пари у спільних торгах ({win_a_pct}% проти {win_b_pct}%)."
                )
        elif is_synth:
            summary_parts.append(
                "Синтетична пара компаній із демонстраційного стенда [SYNTHETIC BENCHMARK] для перевірки графового виявлення координації."
            )

        if aff.get("shared_address"):
            key_reasons.append(f"Пряма афілійованість: обидві компанії зареєстровані за однією адресою ({aff['shared_address']}).")
        if aff.get("shared_officers"):
            key_reasons.append(f"Спільні керівники / посадові особи: {', '.join(aff['shared_officers'][:3])}.")
        if aff.get("shared_contacts"):
            key_reasons.append(
                f"Пряма ознака координації: конкуренти використовували спільні контакти ({', '.join(aff['shared_contacts'])})."
            )
        sync_cnt = int(pf.get("sync_bid_count") or sum(1 for st in shared_tenders if st.get("is_sync_bid")))
        if sync_cnt >= 1:
            key_reasons.append(
                f"Синхронне подання ставок у межах ≤ 15 хвилин у {sync_cnt} спільних закупівлях."
            )
        if shared_tenders:
            sample = shared_tenders[0]
            summary_parts.append(
                f"Приклад спільної закупівлі: «{sample['title'][:95]}» ({sample['prozorro_id']}, "
                f"ставки {sample['bid_a_fmt']} проти {sample['bid_b_fmt']}, різниця {sample['price_diff_pct']:.2f}%)."
            )

    # Додаємо людський опис відхилених ознак із ML/статистики, якщо ризик середній або високий
    top_feats_ua = _extract_top_deviating_features(entity_row)
    if risk in ("high", "medium") and top_feats_ua:
        key_reasons.append(
            "Профіль суттєво відрізняється від більшості інших учасників у базі за показниками: "
            + ", ".join(top_feats_ua)
            + "."
        )

    if entity_row.get("consensus_event"):
        ev = entity_row["consensus_event"]
        key_reasons.append(
            f"Через розбіжність первинних оцінок виконано додаткову консенсусну переперевірку (раунд {ev.get('round_number', 1)})."
        )

    if not key_reasons:
        if risk == "low":
            key_reasons.append("Показники участі, перемог і зв'язків знаходяться в межах типової поведінки учасників бази.")
            key_reasons.append("Ознак замкнутої кооперації, аномально близьких цін або афілійованості не виявлено.")
        elif risk == "insufficient_data":
            key_reasons.append("Накопиченої історії торгів у базі недостатньо для формування статистичних чи поведінкових висновків.")
        else:
            key_reasons.append(str(entity_row.get("reason") or "Виявлено комбіноване відхилення профілю активності."))

    if not summary_parts:
        summary_parts.append(str(entity_row.get("reason") or headline))

    return {
        "headline": headline,
        "summary": " ".join(summary_parts),
        "key_reasons": key_reasons,
    }


def build_mesa_justification(comparison_result: Dict[str, Any]) -> Dict[str, Any]:
    """Формує детерміноване обґрунтування вибору мультиагентного підходу та фреймворку Mesa 3.5.4."""
    rep = comparison_result.get("report") or {}
    approaches = rep.get("approaches") or []
    has_gt = bool(rep.get("has_ground_truth"))
    by_sub = {a.get("sub_mode"): a for a in approaches}

    mesa = by_sub.get("adaptive_consensus")
    avg = by_sub.get("averaging")
    vote = by_sub.get("voting")
    svm = by_sub.get("one_class_svm")
    iforest = by_sub.get("isolation_forest")
    graph = by_sub.get("graph_detector")

    why_multi_agent = [
        "Поєднання різнотипних агентів (поведінкові правила, ML-детектор викидів, Z-score статистика та графовий аналіз) охоплює як індивідуальні відхилення, так і приховані парні зв'язки, недоступні поодиноким алгоритмам.",
        "Стійкість до шуму одного детектора: у класичному статичному ансамблі (Averaging / Voting) кожен алгоритм має незмінну вагу, тому один схильний до хибних тривог детектор (наприклад, One-Class SVM) системно погіршує підсумковий результат.",
        "Ізоляція збоїв і статусу insufficient_data: якщо один агент не має достатньо історії або зазнав технічної помилки, він виключається зі знаменника без викривлення оцінок решти агентів.",
        "Консенсусна переперевірка спірних об'єктів (reverify()): коли думки агентів розходяться, система виконує обмежену кількість раундів цільової переперевірки, зберігаючи вихідні оцінки для аудиту.",
        "Адаптивна довіра (trust_score та type_trust_scores): ваги агентів оновлюються виключно за перевіреним зворотним зв'язком експерта або валідації — без самонакручування та без витоку тестових міток.",
    ]

    why_mesa = [
        "Формалізована архітектура агентного моделювання (mesa.Model, mesa.Agent, AgentSet): кожен аналітичний модуль має власний стан, життєвий цикл і прозору роль замість монолітного скрипту.",
        "Детермінована багатофазна активація: Фаза 1 (чотири аналітичні агенти) → Фаза 2 (первинне узгодження у FusionAgent) → Фаза 3 (обмежений цикл консенсусних переперевірок із захистом від зациклення).",
        "Повна відтворюваність експериментів завдяки фіксованому генератору випадкових чисел (random_seed / rng) і фіксації порядку активації агентів.",
        "Модульна розширюваність: нові спеціалізовані агенти (ціновий, темпоральний, географічний) підключаються до моделі Mesa без переписування конвеєра узгодження та збереження в PostgreSQL.",
    ]

    evidence_points: List[str] = []
    if has_gt and mesa:
        evidence_points.append(
            f"На поточній ізольованій тестовій вибірці Adaptive Multi-Agent (Mesa) показала "
            f"F1={mesa['f1_score']}, Precision={mesa['precision']}, Recall={mesa['recall']}, "
            f"хибних спрацювань FP={mesa['false_positives']}, пропусків FN={mesa['false_negatives']} "
            f"та виконала {mesa['reverification_count']} консенсусних переперевірок за {mesa['runtime_seconds']} с."
        )
        if avg and vote:
            evidence_points.append(
                f"Порівняння зі статичними ансамблями: Static Averaging (F1={avg['f1_score']}, FP={avg['false_positives']}) "
                f"та Static Voting (F1={vote['f1_score']}, FP={vote['false_positives']})."
            )
        if iforest and svm and graph:
            evidence_points.append(
                f"Порівняння з поодинокими детекторами: Isolation Forest (F1={iforest['f1_score']}, FP={iforest['false_positives']}), "
                f"One-Class SVM (F1={svm['f1_score']}, FP={svm['false_positives']}), "
                f"Graph Analysis (F1={graph['f1_score']}, FP={graph['false_positives']} — сильний на графових зв'язках, але не бачить позаграфові викиди)."
            )
    elif mesa:
        evidence_points.append(
            "На реальному датасеті PostgreSQL зовнішня еталонна розмітка (ground_truth) відсутня, тому метрики класифікації (Precision / Recall / F1 / PR-AUC) чесно не обчислюються."
        )
        if svm and avg and vote:
            evidence_points.append(
                f"Операційні спостереження поточного запуску: One-Class SVM позначив {svm['anomalies_detected']} об'єктів, "
                f"через що Static Averaging підняв {avg['anomalies_detected']} тривог (Static Voting — {vote['anomalies_detected']}). "
                f"Adaptive Mesa виділила {mesa['anomalies_detected']} потенційних індикаторів ризику та провела "
                f"{mesa['reverification_count']} консенсусних переперевірок спірних випадків за {mesa['runtime_seconds']} с."
            )
    else:
        evidence_points.append("Запустіть порівняння вище, щоб побачити фактичні цифри поточного прогону.")

    return {
        "why_multi_agent": why_multi_agent,
        "why_mesa": why_mesa,
        "observed_evidence": evidence_points,
    }
