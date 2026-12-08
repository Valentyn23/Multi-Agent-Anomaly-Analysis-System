"""Конвеєр формування ознак (Feature Engineering Pipeline) з інтеграцією PostgreSQL та Neo4j."""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.database.graph_projection import project_postgres_to_neo4j
from src.database.models.company import Company
from src.database.models.features import CompanyFeatures, CompanyPairFeatures
from src.database.neo4j import get_neo4j_session
from src.database.postgres import get_session_factory
from src.features.behavioral_features import compute_behavioral_features, load_contest_participation
from src.features.competitive_features import compute_competitive_features
from src.features.graph_features import compute_graph_features

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Координує обчислення поведінкових, конкурентних і графових ознак та зберігає їх у PostgreSQL."""

    def __init__(self, session_factory: Optional[sessionmaker] = None) -> None:
        self.session_factory = session_factory or get_session_factory()

    @staticmethod
    def _upsert_company_features(
        session: Session,
        company_id: int,
        behav: Dict[str, float | int],
        graph: Dict[str, float | int],
        computed_at: datetime,
    ) -> None:
        record = session.execute(
            select(CompanyFeatures).where(CompanyFeatures.company_id == company_id)
        ).scalars().first()

        if record is None:
            record = CompanyFeatures(company_id=company_id, computed_at=computed_at)
            session.add(record)

        record.total_participations = int(behav["total_participations"])
        record.total_wins = int(behav["total_wins"])
        record.win_rate = float(behav["win_rate"])
        record.avg_competitors = float(behav["avg_competitors"])
        record.avg_tender_participants = float(behav["avg_tender_participants"])
        record.repeat_co_participation_rate = float(behav["repeat_co_participation_rate"])
        record.co_bidding_neighbors_count = int(graph.get("co_bidding_neighbors_count", 0))
        record.degree_centrality = float(graph.get("degree_centrality", 0.0))
        record.pagerank = float(graph.get("pagerank", 0.0))
        record.computed_at = computed_at

    @staticmethod
    def _upsert_pair_features(
        session: Session,
        company_a_id: int,
        company_b_id: int,
        comp_metrics: Dict[str, float | int],
        common_neighbors: int,
        computed_at: datetime,
    ) -> None:
        record = session.execute(
            select(CompanyPairFeatures).where(
                CompanyPairFeatures.company_a_id == company_a_id,
                CompanyPairFeatures.company_b_id == company_b_id,
            )
        ).scalars().first()

        if record is None:
            record = CompanyPairFeatures(
                company_a_id=company_a_id,
                company_b_id=company_b_id,
                computed_at=computed_at,
            )
            session.add(record)

        record.co_participation_count = int(comp_metrics["co_participation_count"])
        record.co_participation_rate = float(comp_metrics["co_participation_rate"])
        record.avg_shared_participants = float(comp_metrics["avg_shared_participants"])
        record.avg_bid_price_diff_pct = float(comp_metrics["avg_bid_price_diff_pct"])
        record.win_share_a_in_shared = float(comp_metrics["win_share_a_in_shared"])
        record.win_share_b_in_shared = float(comp_metrics["win_share_b_in_shared"])
        record.common_neighbors_count = int(common_neighbors)
        record.shared_contact_count = int(comp_metrics.get("shared_contact_count", 0))
        record.sync_bid_count = int(comp_metrics.get("sync_bid_count", 0))
        record.computed_at = computed_at

    def run(self, sync_to_neo4j: bool = True) -> Dict[str, Any]:
        """Виконує повний цикл розрахунку та ідемпотентного збереження ознак у PostgreSQL."""
        start_time = time.perf_counter()
        computed_at = datetime.now(timezone.utc)
        session: Session = self.session_factory()

        try:
            with get_neo4j_session() as neo4j_session:
                if sync_to_neo4j:
                    project_postgres_to_neo4j(session, neo4j_session)

                # Карта company_id <-> edrpou
                company_rows = session.execute(select(Company.id, Company.edrpou)).all()
                id_to_edrpou = {cid: edrpou for cid, edrpou in company_rows}

                # 1. PostgreSQL: поведінкові та конкурентні ознаки
                participation_idx = load_contest_participation(session)
                behavioral = compute_behavioral_features(session, participation_index=participation_idx)
                competitive = compute_competitive_features(session, participation_index=participation_idx)

                # 2. Neo4j GDS: графові ознаки
                graph_res = compute_graph_features(neo4j_session)

            # 3. Ідемпотентне збереження ознак компаній
            default_graph = {
                "co_bidding_neighbors_count": 0,
                "degree_centrality": 0.0,
                "pagerank": 0.0,
            }
            for cid, behav in behavioral.items():
                edrpou = id_to_edrpou.get(cid)
                g_metrics = graph_res.company_metrics.get(edrpou, default_graph) if edrpou else default_graph
                self._upsert_company_features(session, cid, behav, g_metrics, computed_at)

            # 4. Ідемпотентне збереження ознак пар компаній
            active_pairs = set(competitive.keys())
            for (comp_a, comp_b), comp_metrics in competitive.items():
                edrpou_a = id_to_edrpou.get(comp_a, "")
                edrpou_b = id_to_edrpou.get(comp_b, "")
                pair_edrpou_key = tuple(sorted((edrpou_a, edrpou_b)))
                common_cnt = graph_res.pair_common_neighbors.get(pair_edrpou_key, 0)
                self._upsert_pair_features(session, comp_a, comp_b, comp_metrics, common_cnt, computed_at)

            # Прибираємо застарілі записи пар, які більше не мають спільної участі
            existing_pairs = session.execute(select(CompanyPairFeatures)).scalars().all()
            for row in existing_pairs:
                if (row.company_a_id, row.company_b_id) not in active_pairs:
                    session.delete(row)

            session.commit()
            elapsed = round(time.perf_counter() - start_time, 3)
            summary = {
                "status": "completed",
                "companies_processed": len(behavioral),
                "pairs_processed": len(competitive),
                "computed_at": computed_at.isoformat(),
                "duration_seconds": elapsed,
            }
            logger.info(
                "FeaturePipeline завершено за %.3f с: компаній=%d, пар=%d",
                elapsed,
                len(behavioral),
                len(competitive),
            )
            return summary
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def run_feature_pipeline(sync_to_neo4j: bool = True) -> Dict[str, Any]:
    """Зручна точка входу для запуску FeaturePipeline з глобальною фабрикою сесій."""
    return FeaturePipeline().run(sync_to_neo4j=sync_to_neo4j)
