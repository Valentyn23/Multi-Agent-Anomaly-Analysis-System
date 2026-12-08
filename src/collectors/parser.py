"""Розбір та валідація JSON-відповідей Prozorro API v2.5."""

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Set, Tuple

from src.collectors.exceptions import DataValidationError
from src.collectors.normalizer import DataNormalizer

logger = logging.getLogger(__name__)


class TenderParser:
    """Парсер детальних JSON-об'єктів закупівель Prozorro API.

    Підтримує:
    - однолотові процедури (bids[].value);
    - багатолотові процедури (lots[] + bids[].lotValues[].relatedLot);
    - безтендерні процедури звітування (reporting — awards + contracts без bids);
    - визначення переможців за active awards та підтягування постачальників у contracts
      через awardID, якщо контракт у статусі pending не дублює поле suppliers.
    """

    @staticmethod
    def _extract_company_data(org: Dict[str, Any], default_name: str) -> Optional[Dict[str, Any]]:
        """Вилучає та нормалізує дані організації (учасника або постачальника)."""
        if not isinstance(org, dict):
            return None
        ident = org.get("identifier") or {}
        edrpou = DataNormalizer.normalize_edrpou(ident.get("id"))
        if not edrpou:
            return None
        name = DataNormalizer.normalize_string(
            ident.get("legalName") or org.get("name"),
            max_length=512,
            default=default_name,
        )
        contact_point = DataNormalizer.normalize_contact_point(org.get("contactPoint"))
        return {
            "edrpou": edrpou,
            "name": name or default_name,
            "address": DataNormalizer.normalize_address(org.get("address")),
            "contact_name": contact_point.get("name"),
            "contact_phone": contact_point.get("telephone"),
            "contact_email": contact_point.get("email"),
        }

    @classmethod
    def parse_tender_payload(cls, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Розбирає JSON закупівлі у нормалізовану структуру для ORM-мапінгу."""
        if not isinstance(payload, dict):
            raise DataValidationError("Некоректний payload: очікувався словник")

        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        if not isinstance(data, dict):
            raise DataValidationError("Некоректна структура закупівлі: очікувався dict")

        api_uuid = DataNormalizer.normalize_string(data.get("id"), max_length=64)
        tender_public_id = DataNormalizer.normalize_string(data.get("tenderID"), max_length=64)
        prozorro_id = tender_public_id or api_uuid
        if not prozorro_id:
            raise DataValidationError("Закупівля не містить обов'язкового поля id або tenderID")

        title = DataNormalizer.normalize_string(data.get("title"), max_length=512, default="Без назви")
        description = data.get("description")
        status = DataNormalizer.normalize_string(data.get("status"), max_length=64, default="unknown")
        procurement_method = DataNormalizer.normalize_string(data.get("procurementMethod"), max_length=64)
        tender_type = DataNormalizer.normalize_string(data.get("procurementMethodType"), max_length=64)

        value_obj = data.get("value") or {}
        expected_value = DataNormalizer.normalize_amount(value_obj.get("amount")) or Decimal("0.00")
        currency = DataNormalizer.normalize_currency(value_obj.get("currency"))

        # CPV класифікатор
        cpv_code: Optional[str] = None
        cpv_name: Optional[str] = None
        items = data.get("items") or []
        classification = None
        if isinstance(items, list) and items and isinstance(items[0], dict):
            classification = items[0].get("classification")
        if not classification and isinstance(data.get("classification"), dict):
            classification = data.get("classification")
        if isinstance(classification, dict):
            cpv_code = DataNormalizer.normalize_string(classification.get("id"), max_length=16)
            cpv_name = DataNormalizer.normalize_string(classification.get("description"), max_length=256)

        # Часові мітки
        date_created = (
            DataNormalizer.normalize_datetime(data.get("dateCreated"))
            or DataNormalizer.normalize_datetime(data.get("date"))
            or DataNormalizer.normalize_datetime(data.get("dateModified"))
            or datetime.now(timezone.utc)
        )
        date_modified = DataNormalizer.normalize_datetime(data.get("dateModified"))
        tender_period = data.get("tenderPeriod") or {}
        tender_start_date = DataNormalizer.normalize_datetime(tender_period.get("startDate"))
        tender_end_date = DataNormalizer.normalize_datetime(tender_period.get("endDate"))

        # 1. Замовник (ProcuringEntity — обов'язковий для FK)
        pe_raw = data.get("procuringEntity") or {}
        pe_ident = pe_raw.get("identifier") or {}
        pe_edrpou = DataNormalizer.normalize_edrpou(pe_ident.get("id"))
        if not pe_edrpou:
            raise DataValidationError(f"Закупівля {prozorro_id} не містить ЄДРПОУ замовника")

        procuring_entity_data = {
            "edrpou": pe_edrpou,
            "name": DataNormalizer.normalize_string(
                pe_ident.get("legalName") or pe_raw.get("name"),
                max_length=512,
                default="Невідомий замовник",
            ),
            "kind": DataNormalizer.normalize_string(pe_raw.get("kind"), max_length=64),
            "address": DataNormalizer.normalize_address(pe_raw.get("address")),
        }

        # 2. Лоти (Lots)
        lots_data: List[Dict[str, Any]] = []
        raw_lots = data.get("lots") or []
        if isinstance(raw_lots, list):
            for lot in raw_lots:
                if not isinstance(lot, dict):
                    continue
                lot_uuid = DataNormalizer.normalize_string(lot.get("id"), max_length=64)
                if not lot_uuid:
                    continue
                lot_val = lot.get("value") or {}
                lots_data.append({
                    "prozorro_id": lot_uuid,
                    "title": DataNormalizer.normalize_string(lot.get("title"), max_length=512, default="Лот"),
                    "description": lot.get("description"),
                    "status": DataNormalizer.normalize_string(lot.get("status"), max_length=64, default="active"),
                    "expected_value": DataNormalizer.normalize_amount(lot_val.get("amount")),
                    "currency": DataNormalizer.normalize_currency(lot_val.get("currency") or currency),
                })

        # 3. Кваліфікація та переможці (Awards)
        award_map: Dict[str, Dict[str, Any]] = {}
        winning_pairs: Set[Tuple[str, Optional[str]]] = set()
        winning_bid_ids: Set[str] = set()

        raw_awards = data.get("awards") or []
        if isinstance(raw_awards, list):
            for aw in raw_awards:
                if not isinstance(aw, dict):
                    continue
                aw_id = DataNormalizer.normalize_string(aw.get("id"), max_length=64)
                bid_id = DataNormalizer.normalize_string(aw.get("bid_id"), max_length=64)
                lot_id = DataNormalizer.normalize_string(aw.get("lotID"), max_length=64)
                aw_status = DataNormalizer.normalize_string(aw.get("status"), max_length=64)
                if aw_id:
                    award_map[aw_id] = aw
                if bid_id and aw_status == "active":
                    winning_pairs.add((bid_id, lot_id))
                    winning_bid_ids.add(bid_id)

        # 4. Тендерні пропозиції (Bids та lotValues)
        bids_data: List[Dict[str, Any]] = []
        bid_tenderer_map: Dict[str, Dict[str, Any]] = {}
        raw_bids = data.get("bids") or []
        if isinstance(raw_bids, list):
            for bid in raw_bids:
                if not isinstance(bid, dict):
                    continue
                bid_uuid = DataNormalizer.normalize_string(bid.get("id"), max_length=64)
                if not bid_uuid:
                    continue

                tenderers = bid.get("tenderers") or []
                if not isinstance(tenderers, list) or not tenderers:
                    # Пропозиції у період до розкриття не містять персональних даних учасників
                    continue

                company_data = cls._extract_company_data(tenderers[0], default_name="Учасник торгів")
                if not company_data:
                    continue

                bid_tenderer_map[bid_uuid] = company_data
                bid_date = (
                    DataNormalizer.normalize_datetime(bid.get("date"))
                    or DataNormalizer.normalize_datetime(bid.get("submissionDate"))
                    or date_created
                )

                lot_values = bid.get("lotValues") or []
                if isinstance(lot_values, list) and len(lot_values) > 0:
                    for lv in lot_values:
                        if not isinstance(lv, dict):
                            continue
                        related_lot = DataNormalizer.normalize_string(lv.get("relatedLot"), max_length=64)
                        if not related_lot:
                            continue
                        lv_val = lv.get("value") or lv.get("initialValue") or bid.get("value") or {}
                        lv_amount = DataNormalizer.normalize_amount(lv_val.get("amount"))
                        if lv_amount is None:
                            continue
                        lv_currency = DataNormalizer.normalize_currency(lv_val.get("currency") or currency)
                        lv_status = DataNormalizer.normalize_string(
                            lv.get("status") or bid.get("status"),
                            max_length=64,
                            default="active",
                        )
                        lv_date = DataNormalizer.normalize_datetime(lv.get("date")) or bid_date

                        is_winner = (bid_uuid, related_lot) in winning_pairs or (
                            (bid_uuid, None) in winning_pairs and len(lots_data) == 1
                        )

                        bids_data.append({
                            "prozorro_id": f"{bid_uuid}:{related_lot}",
                            "lot_prozorro_id": related_lot,
                            "company": company_data,
                            "amount": lv_amount,
                            "currency": lv_currency,
                            "status": lv_status or "active",
                            "is_winner": is_winner,
                            "submitted_at": lv_date,
                        })
                else:
                    b_val = bid.get("value") or bid.get("initialValue") or {}
                    b_amount = DataNormalizer.normalize_amount(b_val.get("amount"))
                    if b_amount is None:
                        continue
                    b_currency = DataNormalizer.normalize_currency(b_val.get("currency") or currency)
                    b_status = DataNormalizer.normalize_string(bid.get("status"), max_length=64, default="active")
                    single_lot_id = lots_data[0]["prozorro_id"] if len(lots_data) == 1 else None
                    is_winner = (bid_uuid in winning_bid_ids)

                    bids_data.append({
                        "prozorro_id": bid_uuid,
                        "lot_prozorro_id": single_lot_id,
                        "company": company_data,
                        "amount": b_amount,
                        "currency": b_currency,
                        "status": b_status or "active",
                        "is_winner": is_winner,
                        "submitted_at": bid_date,
                    })

        # 5. Договори (Contracts) з fallback постачальника через awardID -> award.suppliers / bid.tenderers
        contracts_data: List[Dict[str, Any]] = []
        raw_contracts = data.get("contracts") or []
        if isinstance(raw_contracts, list):
            for c in raw_contracts:
                if not isinstance(c, dict):
                    continue
                c_uuid = DataNormalizer.normalize_string(c.get("id"), max_length=64)
                c_public_id = DataNormalizer.normalize_string(c.get("contractID"), max_length=64)
                c_prozorro_id = c_uuid or c_public_id
                if not c_prozorro_id:
                    continue

                award_id = DataNormalizer.normalize_string(c.get("awardID"), max_length=64)
                linked_award = award_map.get(award_id) if award_id else None

                suppliers = c.get("suppliers")
                if (not suppliers or not isinstance(suppliers, list)) and linked_award:
                    suppliers = linked_award.get("suppliers")

                supplier_data: Optional[Dict[str, Any]] = None
                if isinstance(suppliers, list) and suppliers:
                    supplier_data = cls._extract_company_data(suppliers[0], default_name="Постачальник")
                elif linked_award and linked_award.get("bid_id"):
                    supplier_data = bid_tenderer_map.get(str(linked_award["bid_id"]))

                if not supplier_data:
                    logger.debug("Договір %s пропущено: не знайдено постачальника з ЄДРПОУ", c_prozorro_id)
                    continue

                c_val = c.get("value") or (linked_award.get("value") if linked_award else {}) or {}
                c_amount = DataNormalizer.normalize_amount(c_val.get("amount")) or Decimal("0.00")
                c_currency = DataNormalizer.normalize_currency(c_val.get("currency") or currency)
                c_status = DataNormalizer.normalize_string(c.get("status"), max_length=64, default="active")
                c_number = DataNormalizer.normalize_string(c.get("contractNumber"), max_length=128)
                date_signed = DataNormalizer.normalize_datetime(c.get("dateSigned"))
                period = c.get("period") or {}
                date_start = DataNormalizer.normalize_datetime(period.get("startDate"))
                date_end = DataNormalizer.normalize_datetime(period.get("endDate"))

                lot_prozorro_id = (
                    DataNormalizer.normalize_string(linked_award.get("lotID"), max_length=64)
                    if linked_award
                    else None
                )

                contracts_data.append({
                    "prozorro_id": c_prozorro_id,
                    "contract_number": c_number,
                    "lot_prozorro_id": lot_prozorro_id,
                    "supplier": supplier_data,
                    "amount": c_amount,
                    "currency": c_currency,
                    "status": c_status or "active",
                    "date_signed": date_signed,
                    "date_start": date_start,
                    "date_end": date_end,
                })

        return {
            "tender": {
                "prozorro_id": prozorro_id,
                "prozorro_uuid": api_uuid,
                "title": title,
                "description": description,
                "status": status,
                "procurement_method": procurement_method,
                "tender_type": tender_type,
                "expected_value": expected_value,
                "currency": currency,
                "cpv_code": cpv_code,
                "cpv_name": cpv_name,
                "date_created": date_created,
                "date_modified": date_modified,
                "tender_start_date": tender_start_date,
                "tender_end_date": tender_end_date,
                "raw_data": data,
            },
            "procuring_entity": procuring_entity_data,
            "lots": lots_data,
            "bids": bids_data,
            "contracts": contracts_data,
        }
