"""Репозиторій збереження та читання результатів виявлення аномалій у PostgreSQL."""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.database.models.anomaly import AnalysisRun, AnomalyDetection
from src.database.postgres import get_session_factory


class AnomalyResultRepository:
    """Відповідає за збереження запусків аналізу та результатів детекторів у PostgreSQL."""

    def __init__(self, session_factory: Optional[sessionmaker] = None) -> None:
        self.session_factory = session_factory or get_session_factory()

    @staticmethod
    def save_run_in_session(
        session: Session,
        run_uuid: str,
        detectors_executed: List[str],
        results: List[AnomalyDetectionResult],
        status: str,
        started_at: datetime,
        finished_at: datetime,
        notes: Optional[str] = None,
    ) -> AnalysisRun:
        """Зберігає запис `AnalysisRun` та пов'язані `AnomalyDetection` у межах сесії."""
        anomalies_count = sum(1 for r in results if r.is_anomaly)
        run_obj = AnalysisRun(
            run_uuid=run_uuid,
            status=status,
            detectors_executed=detectors_executed,
            total_entities_analyzed=len(results),
            total_anomalies_detected=anomalies_count,
            notes=notes,
            started_at=started_at,
            finished_at=finished_at,
        )
        session.add(run_obj)
        session.flush()

        orm_rows = []
        for item in results:
            orm_rows.append(
                AnomalyDetection(
                    analysis_run_id=run_obj.id,
                    entity_type=item.entity_type,
                    company_id=item.entity_id if item.entity_type == "company" else None,
                    company_pair_id=item.entity_id if item.entity_type == "company_pair" else None,
                    company_a_id=item.company_a_id,
                    company_b_id=item.company_b_id,
                    detector_name=item.detector_name,
                    anomaly_score=item.anomaly_score,
                    is_anomaly=item.is_anomaly,
                    status=item.status,
                    reason=item.reason,
                    details=item.details,
                )
            )
        if orm_rows:
            session.add_all(orm_rows)
            session.flush()

        return run_obj

    def save_run(
        self,
        run_uuid: str,
        detectors_executed: List[str],
        results: List[AnomalyDetectionResult],
        status: str,
        started_at: datetime,
        finished_at: datetime,
        notes: Optional[str] = None,
    ) -> int:
        """Атомарно зберігає результати запуску в PostgreSQL і повертає `analysis_run_id`."""
        session: Session = self.session_factory()
        try:
            run_obj = self.save_run_in_session(
                session=session,
                run_uuid=run_uuid,
                detectors_executed=detectors_executed,
                results=results,
                status=status,
                started_at=started_at,
                finished_at=finished_at,
                notes=notes,
            )
            session.commit()
            return run_obj.id
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_detections_by_run_id(self, analysis_run_id: int) -> List[AnomalyDetection]:
        """Повертає збережені результати для заданого `analysis_run_id`."""
        session: Session = self.session_factory()
        try:
            stmt = (
                select(AnomalyDetection)
                .where(AnomalyDetection.analysis_run_id == analysis_run_id)
                .order_by(AnomalyDetection.id)
            )
            return list(session.execute(stmt).scalars().all())
        finally:
            session.close()
