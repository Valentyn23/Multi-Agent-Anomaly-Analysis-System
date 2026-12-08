"""Контрольований синтетичний стенд [SYNTHETIC BENCHMARK] для локального дашборду.

Генерує ізольовані train / validation / test вибірки в оперативній пам'яті
без запису синтетичних компаній або тендерів у робочі таблиці PostgreSQL.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.agents.reputation import EntityKey, FeedbackTarget
from src.anomaly_detection.data_loader import CompanyFeatureRecord, PairFeatureRecord


@dataclass
class SyntheticBenchmarkDataset:
    """Контейнер ізольованих вибірок для демонстрації та порівняння режимів."""

    train_companies: List[CompanyFeatureRecord]
    val_companies: List[CompanyFeatureRecord]
    val_pairs: List[PairFeatureRecord]
    val_ground_truth: Dict[EntityKey, FeedbackTarget]
    test_companies: List[CompanyFeatureRecord]
    test_pairs: List[PairFeatureRecord]
    test_ground_truth: Dict[EntityKey, bool]
    synthetic_links: List[Dict[str, object]]


def _build_company(
    cid: int,
    participations: float,
    wins: float,
    win_rate: float,
    avg_comp: float,
    avg_part: float,
    repeat_rate: float,
    neighbors: float,
    deg: float,
    pr: float,
    tag: str,
) -> CompanyFeatureRecord:
    return CompanyFeatureRecord(
        company_id=cid,
        edrpou=f"99{cid:06d}",
        name=f"[SYNTHETIC BENCHMARK] {tag} #{cid}",
        total_participations=participations,
        total_wins=wins,
        win_rate=win_rate,
        avg_competitors=avg_comp,
        avg_tender_participants=avg_part,
        repeat_co_participation_rate=repeat_rate,
        co_bidding_neighbors_count=neighbors,
        degree_centrality=deg,
        pagerank=pr,
    )


def _generate_split(
    offset: int,
    seed: int,
    n_normal: int,
    include_borderline: bool,
) -> Tuple[List[CompanyFeatureRecord], List[PairFeatureRecord], Dict[EntityKey, bool], List[Dict[str, object]]]:
    rng = np.random.default_rng(seed)
    companies: List[CompanyFeatureRecord] = []
    gt: Dict[EntityKey, bool] = {}

    for i in range(1, n_normal + 1):
        cid = offset + i
        companies.append(
            _build_company(
                cid=cid,
                participations=float(rng.integers(5, 10)),
                wins=float(rng.integers(1, 4)),
                win_rate=float(rng.uniform(0.15, 0.35)),
                avg_comp=float(rng.uniform(2.5, 4.5)),
                avg_part=float(rng.uniform(3.5, 5.5)),
                repeat_rate=float(rng.uniform(0.05, 0.25)),
                neighbors=float(rng.integers(3, 7)),
                deg=float(rng.uniform(0.12, 0.28)),
                pr=float(rng.uniform(0.18, 0.32)),
                tag="Типовий учасник",
            )
        )
        gt[("company", (cid,))] = False

    anom_a = _build_company(
        cid=offset + 201,
        participations=16.0,
        wins=15.0,
        win_rate=0.94,
        avg_comp=1.0,
        avg_part=2.0,
        repeat_rate=0.92,
        neighbors=1.0,
        deg=0.04,
        pr=0.90,
        tag="Кластер A (домінуючий переможець)",
    )
    anom_b = _build_company(
        cid=offset + 202,
        participations=15.0,
        wins=1.0,
        win_rate=0.07,
        avg_comp=1.0,
        avg_part=2.0,
        repeat_rate=0.90,
        neighbors=1.0,
        deg=0.04,
        pr=0.82,
        tag="Кластер B (супутній учасник)",
    )
    companies.extend([anom_a, anom_b])
    gt[("company", (anom_a.company_id,))] = True
    gt[("company", (anom_b.company_id,))] = True

    if include_borderline:
        border = _build_company(
            cid=offset + 203,
            participations=12.0,
            wins=1.0,
            win_rate=0.08,
            avg_comp=3.0,
            avg_part=4.0,
            repeat_rate=0.68,
            neighbors=2.0,
            deg=0.45,
            pr=0.68,
            tag="Спірний профіль",
        )
        # Неграфова поведінково-статистична аномалія: одиночний домінуючий постачальник
        # у майже безконкурентних торгах без повторюваного картельного партнера.
        solo_monopolist = _build_company(
            cid=offset + 204,
            participations=22.0,
            wins=21.0,
            win_rate=0.95,
            avg_comp=0.15,
            avg_part=1.15,
            repeat_rate=0.12,
            neighbors=2.0,
            deg=0.05,
            pr=0.22,
            tag="Безконкурентний монополіст (неграфова аномалія)",
        )
        companies.extend([border, solo_monopolist])
        gt[("company", (border.company_id,))] = True
        gt[("company", (solo_monopolist.company_id,))] = True

    pairs = [
        PairFeatureRecord(
            pair_id=offset + 1,
            company_a_id=offset + 1,
            company_b_id=offset + 2,
            edrpou_a=f"99{offset+1:06d}",
            edrpou_b=f"99{offset+2:06d}",
            co_participation_count=2.0,
            co_participation_rate=0.05,
            avg_shared_participants=4.0,
            avg_bid_price_diff_pct=12.0,
            win_share_a_in_shared=0.40,
            win_share_b_in_shared=0.20,
            common_neighbors_count=3.0,
        ),
        PairFeatureRecord(
            pair_id=offset + 2,
            company_a_id=anom_a.company_id,
            company_b_id=anom_b.company_id,
            edrpou_a=anom_a.edrpou,
            edrpou_b=anom_b.edrpou,
            co_participation_count=8.0,
            co_participation_rate=0.88,
            avg_shared_participants=2.0,
            avg_bid_price_diff_pct=0.4,
            win_share_a_in_shared=0.90,
            win_share_b_in_shared=0.10,
            common_neighbors_count=1.0,
        ),
    ]
    gt[("company_pair", (offset + 1, offset + 2))] = False
    gt[("company_pair", (anom_a.company_id, anom_b.company_id))] = True

    links: List[Dict[str, object]] = [
        {
            "source_id": anom_a.company_id,
            "target_id": anom_b.company_id,
            "edge_type": "CO_PARTICIPATED",
            "label": "Спільна участь: 8 торгів (diff 0.4%)",
            "weight": 8,
        },
        {
            "source_id": offset + 1,
            "target_id": offset + 2,
            "edge_type": "CO_PARTICIPATED",
            "label": "Спільна участь: 2 торги",
            "weight": 2,
        },
    ]
    return companies, pairs, gt, links


def build_synthetic_benchmark(seed: int = 42) -> SyntheticBenchmarkDataset:
    """Створює непересічні train / val / test вибірки для [SYNTHETIC BENCHMARK]."""
    train_c, _, _, _ = _generate_split(offset=1000, seed=seed, n_normal=35, include_borderline=False)
    val_c, val_p, val_gt_raw, _ = _generate_split(offset=2000, seed=seed + 100, n_normal=28, include_borderline=True)
    test_c, test_p, test_gt, links = _generate_split(offset=3000, seed=seed + 200, n_normal=28, include_borderline=True)

    val_feedback: Dict[EntityKey, FeedbackTarget] = {
        key: (flag, "collusion" if flag and key[0] == "company_pair" else ("behavioral" if flag else "normal"))
        for key, flag in val_gt_raw.items()
    }

    return SyntheticBenchmarkDataset(
        train_companies=train_c,
        val_companies=val_c,
        val_pairs=val_p,
        val_ground_truth=val_feedback,
        test_companies=test_c,
        test_pairs=test_p,
        test_ground_truth=test_gt,
        synthetic_links=links,
    )
