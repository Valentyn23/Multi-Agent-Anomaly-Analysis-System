"""Конкурентні ознаки для релевантних пар компаній на основі Prozorro-даних."""

from collections import defaultdict
from itertools import combinations
from typing import Dict, Optional, Sequence, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database.models.company import Company
from src.database.models.company_officer import CompanyOfficer
from src.features.behavioral_features import (
    ContestKey,
    ContestParticipationIndex,
    load_contest_participation,
)

PairKey = Tuple[int, int]  # (company_a_id, company_b_id) де company_a_id < company_b_id


def compute_competitive_features(
    session: Session,
    company_ids: Optional[Sequence[int]] = None,
    participation_index: Optional[ContestParticipationIndex] = None,
) -> Dict[PairKey, Dict[str, float | int]]:
    """Обчислює конкурентні ознаки для кожної пари компаній, що зустрілися в торгах.

    Повертає словник `{(company_a_id, company_b_id): {...}}` із метриками:
    - `co_participation_count`: частота (кількість) спільної участі;
    - `co_participation_rate`: індекс Жаккара спільної участі;
    - `avg_shared_participants`: середня кількість учасників у спільних торгах пари;
    - `avg_bid_price_diff_pct`: середня відносна різниця цінових пропозицій (%);
    - `win_share_a_in_shared`: частка перемог компанії A у спільних закупівлях;
    - `win_share_b_in_shared`: частка перемог компанії B у спільних закупівлях.
    """
    idx = participation_index or load_contest_participation(session, company_ids=company_ids)
    allowed = set(idx.company_ids)

    contacts_map: Dict[int, Tuple[Optional[str], Optional[str]]] = {
        cid: (cphone, cemail)
        for cid, cphone, cemail in session.execute(
            select(Company.id, Company.contact_phone, Company.contact_email)
        ).all()
    }
    officers_by_company: Dict[int, Set[int]] = defaultdict(set)
    for cid, pid in session.execute(
        select(CompanyOfficer.company_id, CompanyOfficer.person_id)
    ).all():
        officers_by_company[cid].add(pid)

    shared_contests_by_pair: Dict[PairKey, Set[ContestKey]] = defaultdict(set)
    for ckey, participants in idx.contest_participants.items():
        filtered = sorted(cid for cid in participants if cid in allowed)
        if len(filtered) < 2:
            continue
        for comp_a, comp_b in combinations(filtered, 2):
            shared_contests_by_pair[(comp_a, comp_b)].add(ckey)

    results: Dict[PairKey, Dict[str, float | int]] = {}
    for (comp_a, comp_b), shared_contests in shared_contests_by_pair.items():
        co_count = len(shared_contests)
        union_count = len(idx.company_contests.get(comp_a, set()) | idx.company_contests.get(comp_b, set()))
        co_rate = co_count / union_count if union_count > 0 else 0.0

        shared_participants = []
        price_diffs_pct = []
        wins_a = 0
        wins_b = 0
        sync_bids = 0

        for ckey in shared_contests:
            shared_participants.append(len(idx.contest_participants.get(ckey, set())))
            winners = idx.contest_winners.get(ckey, set())
            if comp_a in winners:
                wins_a += 1
            if comp_b in winners:
                wins_b += 1

            bids = idx.contest_bids.get(ckey, {})
            if comp_a in bids and comp_b in bids:
                pa = bids[comp_a]
                pb = bids[comp_b]
                denom = max(pa, pb)
                diff_pct = (abs(pa - pb) / denom * 100.0) if denom > 0 else 0.0
                price_diffs_pct.append(diff_pct)

            bid_times = idx.contest_bid_times.get(ckey, {})
            if comp_a in bid_times and comp_b in bid_times:
                dt_diff = abs((bid_times[comp_a] - bid_times[comp_b]).total_seconds())
                if dt_diff <= 900.0:
                    sync_bids += 1

        phone_a, email_a = contacts_map.get(comp_a, (None, None))
        phone_b, email_b = contacts_map.get(comp_b, (None, None))
        shared_contact_cnt = 0
        if phone_a and phone_b and phone_a == phone_b:
            shared_contact_cnt += 1
        if email_a and email_b and email_a == email_b:
            shared_contact_cnt += 1
        common_officers = officers_by_company.get(comp_a, set()) & officers_by_company.get(comp_b, set())
        shared_contact_cnt += len(common_officers)

        avg_diff_pct = sum(price_diffs_pct) / len(price_diffs_pct) if price_diffs_pct else 0.0

        results[(comp_a, comp_b)] = {
            "co_participation_count": co_count,
            "co_participation_rate": round(co_rate, 6),
            "avg_shared_participants": round(sum(shared_participants) / co_count, 6),
            "avg_bid_price_diff_pct": round(avg_diff_pct, 6),
            "win_share_a_in_shared": round(wins_a / co_count, 6),
            "win_share_b_in_shared": round(wins_b / co_count, 6),
            "shared_contact_count": shared_contact_cnt,
            "sync_bid_count": sync_bids,
        }

    return results
