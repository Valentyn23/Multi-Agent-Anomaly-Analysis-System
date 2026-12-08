"""Поведінкові ознаки компаній на основі даних публічних закупівель PostgreSQL."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, Sequence, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database.models.bid import Bid
from src.database.models.company import Company
from src.database.models.contract import Contract

ContestKey = Tuple[int, Optional[int]]  # (tender_id, lot_id)


@dataclass
class ContestParticipationIndex:
    """Індекс участей, перемог та цін по кожному окремому конкурсу (тендеру або лоту)."""

    company_ids: list[int]
    company_contests: Dict[int, Set[ContestKey]]
    contest_participants: Dict[ContestKey, Set[int]]
    contest_bids: Dict[ContestKey, Dict[int, float]]
    contest_winners: Dict[ContestKey, Set[int]]
    contest_bid_times: Dict[ContestKey, Dict[int, datetime]] = field(default_factory=dict)


def load_contest_participation(
    session: Session,
    company_ids: Optional[Sequence[int]] = None,
) -> ContestParticipationIndex:
    """Завантажує з PostgreSQL агрегований індекс участей, цін і перемог по конкурсах.

    Один конкурс визначається парою `(tender_id, lot_id)` — це забезпечує коректний
    облік конкуренції як у безлотових закупівлях, так і в кожному окремому лоті.
    """
    comp_stmt = select(Company.id).order_by(Company.id)
    if company_ids is not None:
        comp_stmt = comp_stmt.where(Company.id.in_(list(company_ids)))
    target_companies = list(session.execute(comp_stmt).scalars().all())

    company_contests: Dict[int, Set[ContestKey]] = {cid: set() for cid in target_companies}
    contest_participants: Dict[ContestKey, Set[int]] = defaultdict(set)
    contest_bids: Dict[ContestKey, Dict[int, float]] = defaultdict(dict)
    contest_winners: Dict[ContestKey, Set[int]] = defaultdict(set)
    contest_bid_times: Dict[ContestKey, Dict[int, datetime]] = defaultdict(dict)

    # Завантажуємо всі ставки (щоб знати реальну кількість конкурентів у конкурсах цільових компаній)
    bids = session.execute(
        select(Bid.tender_id, Bid.lot_id, Bid.company_id, Bid.amount, Bid.is_winner, Bid.submitted_at)
    ).all()
    for tender_id, lot_id, comp_id, amount, is_winner, submitted_at in bids:
        ckey: ContestKey = (tender_id, lot_id)
        contest_participants[ckey].add(comp_id)
        price = float(amount)
        if comp_id not in contest_bids[ckey] or price < contest_bids[ckey][comp_id]:
            contest_bids[ckey][comp_id] = price
        if submitted_at is not None:
            prev_dt = contest_bid_times[ckey].get(comp_id)
            if prev_dt is None or submitted_at < prev_dt:
                contest_bid_times[ckey][comp_id] = submitted_at
        if is_winner:
            contest_winners[ckey].add(comp_id)
        if comp_id in company_contests:
            company_contests[comp_id].add(ckey)

    # Додатково звіряємо перемоги за укладеними договорами (включно з прямими договорами без Bid)
    contracts = session.execute(
        select(Contract.tender_id, Contract.lot_id, Contract.supplier_company_id)
    ).all()
    for tender_id, lot_id, supplier_id in contracts:
        ckey = (tender_id, lot_id)
        if supplier_id is None:
            continue
        if supplier_id in contest_participants[ckey]:
            contest_winners[ckey].add(supplier_id)
        elif not contest_participants[ckey]:
            # Прямий договір без ставок (reporting / limited): фіксуємо участь і перемогу з 0 конкурентів
            contest_participants[ckey].add(supplier_id)
            contest_winners[ckey].add(supplier_id)
            if supplier_id in company_contests:
                company_contests[supplier_id].add(ckey)

    return ContestParticipationIndex(
        company_ids=target_companies,
        company_contests=company_contests,
        contest_participants=dict(contest_participants),
        contest_bids=dict(contest_bids),
        contest_winners=dict(contest_winners),
        contest_bid_times=dict(contest_bid_times),
    )


def compute_behavioral_features(
    session: Session,
    company_ids: Optional[Sequence[int]] = None,
    participation_index: Optional[ContestParticipationIndex] = None,
) -> Dict[int, Dict[str, float | int]]:
    """Обчислює 5 поведінкових ознак (+ середню кількість учасників) для кожної компанії.

    Повертає словник `{company_id: {...}}` із метриками:
    - `total_participations`: загальна кількість участей у торгах/лотах;
    - `total_wins`: кількість перемог;
    - `win_rate`: коефіцієнт перемог (`total_wins / total_participations`);
    - `avg_competitors`: середня кількість конкурентів у конкурсах компанії;
    - `avg_tender_participants`: середня кількість усіх учасників конкурсів компанії;
    - `repeat_co_participation_rate`: частка участей із повторюваними партнерами (>=2 разів).
    """
    idx = participation_index or load_contest_participation(session, company_ids=company_ids)
    results: Dict[int, Dict[str, float | int]] = {}

    for cid in idx.company_ids:
        contests = idx.company_contests.get(cid, set())
        total_participations = len(contests)

        if total_participations == 0:
            results[cid] = {
                "total_participations": 0,
                "total_wins": 0,
                "win_rate": 0.0,
                "avg_competitors": 0.0,
                "avg_tender_participants": 0.0,
                "repeat_co_participation_rate": 0.0,
            }
            continue

        total_wins = 0
        competitors_counts = []
        participants_counts = []
        partner_freq: Dict[int, int] = defaultdict(int)

        for ckey in contests:
            participants = idx.contest_participants.get(ckey, set())
            n_participants = len(participants)
            participants_counts.append(n_participants)
            competitors_counts.append(max(0, n_participants - 1))

            if cid in idx.contest_winners.get(ckey, set()):
                total_wins += 1

            for other_id in participants:
                if other_id != cid:
                    partner_freq[other_id] += 1

        repeated_partners = {pid for pid, cnt in partner_freq.items() if cnt >= 2}
        repeat_contests = sum(
            1
            for ckey in contests
            if idx.contest_participants.get(ckey, set()) & repeated_partners
        )

        results[cid] = {
            "total_participations": total_participations,
            "total_wins": total_wins,
            "win_rate": round(total_wins / total_participations, 6),
            "avg_competitors": round(sum(competitors_counts) / total_participations, 6),
            "avg_tender_participants": round(sum(participants_counts) / total_participations, 6),
            "repeat_co_participation_rate": round(repeat_contests / total_participations, 6),
        }

    return results
