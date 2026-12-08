"""Завантаження сформованих ознак Етапу 6 з PostgreSQL для детекторів аномалій."""

from dataclasses import dataclass
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.company import Company
from src.database.models.features import CompanyFeatures, CompanyPairFeatures
from src.database.postgres import get_session_factory


@dataclass
class CompanyFeatureRecord:
    """Числові та ідентифікаційні дані однієї компанії з таблиці `company_features`."""

    company_id: int
    edrpou: str
    name: str
    total_participations: float
    total_wins: float
    win_rate: float
    avg_competitors: float
    avg_tender_participants: float
    repeat_co_participation_rate: float
    co_bidding_neighbors_count: float
    degree_centrality: float
    pagerank: float


@dataclass
class PairFeatureRecord:
    """Числові та ідентифікаційні дані релевантної пари з таблиці `company_pair_features`."""

    pair_id: Optional[int]
    company_a_id: int
    company_b_id: int
    edrpou_a: str
    edrpou_b: str
    co_participation_count: float
    co_participation_rate: float
    avg_shared_participants: float
    avg_bid_price_diff_pct: float
    win_share_a_in_shared: float
    win_share_b_in_shared: float
    common_neighbors_count: float


class FeatureDataLoader:
    """Читає ознаки компаній та пар із PostgreSQL без модифікації даних."""

    def __init__(self, session_factory: Optional[sessionmaker] = None) -> None:
        self.session_factory = session_factory or get_session_factory()

    @staticmethod
    def fetch_company_features(session: Session) -> List[CompanyFeatureRecord]:
        stmt = (
            select(CompanyFeatures, Company.edrpou, Company.name)
            .join(Company, CompanyFeatures.company_id == Company.id)
            .order_by(CompanyFeatures.company_id)
        )
        rows = session.execute(stmt).all()
        return [
            CompanyFeatureRecord(
                company_id=cf.company_id,
                edrpou=edrpou,
                name=name,
                total_participations=float(cf.total_participations),
                total_wins=float(cf.total_wins),
                win_rate=float(cf.win_rate),
                avg_competitors=float(cf.avg_competitors),
                avg_tender_participants=float(cf.avg_tender_participants),
                repeat_co_participation_rate=float(cf.repeat_co_participation_rate),
                co_bidding_neighbors_count=float(cf.co_bidding_neighbors_count),
                degree_centrality=float(cf.degree_centrality),
                pagerank=float(cf.pagerank),
            )
            for cf, edrpou, name in rows
        ]

    @staticmethod
    def fetch_pair_features(session: Session) -> List[PairFeatureRecord]:
        companies = dict(session.execute(select(Company.id, Company.edrpou)).all())
        pairs = session.execute(
            select(CompanyPairFeatures).order_by(CompanyPairFeatures.company_a_id, CompanyPairFeatures.company_b_id)
        ).scalars().all()
        return [
            PairFeatureRecord(
                pair_id=pf.id,
                company_a_id=pf.company_a_id,
                company_b_id=pf.company_b_id,
                edrpou_a=companies.get(pf.company_a_id, str(pf.company_a_id)),
                edrpou_b=companies.get(pf.company_b_id, str(pf.company_b_id)),
                co_participation_count=float(pf.co_participation_count),
                co_participation_rate=float(pf.co_participation_rate),
                avg_shared_participants=float(pf.avg_shared_participants),
                avg_bid_price_diff_pct=float(pf.avg_bid_price_diff_pct),
                win_share_a_in_shared=float(pf.win_share_a_in_shared),
                win_share_b_in_shared=float(pf.win_share_b_in_shared),
                common_neighbors_count=float(pf.common_neighbors_count),
            )
            for pf in pairs
        ]

    def load_all(self) -> tuple[List[CompanyFeatureRecord], List[PairFeatureRecord]]:
        session = self.session_factory()
        try:
            return self.fetch_company_features(session), self.fetch_pair_features(session)
        finally:
            session.close()
