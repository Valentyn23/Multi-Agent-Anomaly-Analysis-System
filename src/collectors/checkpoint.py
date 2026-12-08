"""Керування контрольними точками збору даних (Checkpoint / Resume) у PostgreSQL."""

import logging
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from src.collectors.exceptions import CheckpointError
from src.database.models.checkpoint import CollectorCheckpoint

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Менеджер надійного збереження та відновлення прогресу Prozorro Collector.

    Всі оновлення курсору (`offset_token`) виконуються в переданій сесії без
    автономного commit — курсор фіксується атомарно разом із зібраними закупівлями.
    """

    def get_or_create_checkpoint(self, session: Session, collector_name: str) -> CollectorCheckpoint:
        """Повертає існуючу контрольну точку або створює нову в поточній сесії."""
        try:
            checkpoint = (
                session.query(CollectorCheckpoint)
                .filter_by(collector_name=collector_name)
                .first()
            )
            if not checkpoint:
                checkpoint = CollectorCheckpoint(
                    collector_name=collector_name,
                    offset_token=None,
                    last_date_modified=None,
                    last_tender_id=None,
                    total_collected=0,
                    status="idle",
                )
                session.add(checkpoint)
                session.flush()
                logger.info("Створено нову контрольну точку '%s'", collector_name)
            return checkpoint
        except Exception as exc:
            raise CheckpointError(f"Помилка читання/створення контрольної точки '{collector_name}': {exc}") from exc

    def load_offset(self, session: Session, collector_name: str) -> Optional[str]:
        """Повертає останній підтверджений `offset_token` або None."""
        checkpoint = self.get_or_create_checkpoint(session, collector_name)
        return checkpoint.offset_token

    def commit_progress(
        self,
        session: Session,
        collector_name: str,
        offset_token: Optional[str],
        last_date_modified: Optional[datetime] = None,
        last_tender_id: Optional[str] = None,
        increment_collected: int = 0,
        status: str = "running",
    ) -> CollectorCheckpoint:
        """Оновлює стан контрольної точки в поточній транзакції."""
        try:
            checkpoint = self.get_or_create_checkpoint(session, collector_name)
            if offset_token is not None:
                checkpoint.offset_token = offset_token
            if last_date_modified is not None:
                checkpoint.last_date_modified = last_date_modified
            if last_tender_id is not None:
                checkpoint.last_tender_id = last_tender_id
            checkpoint.total_collected += max(0, increment_collected)
            checkpoint.status = status
            checkpoint.last_error = None
            session.flush()
            return checkpoint
        except Exception as exc:
            raise CheckpointError(f"Помилка оновлення контрольної точки '{collector_name}': {exc}") from exc

    def record_error(self, session: Session, collector_name: str, error_message: str) -> None:
        """Фіксує повідомлення про помилку без зміни `offset_token`."""
        try:
            checkpoint = self.get_or_create_checkpoint(session, collector_name)
            checkpoint.status = "error"
            checkpoint.last_error = error_message[:2000]
            session.flush()
        except Exception as exc:
            logger.error("Не вдалося зберегти помилку в checkpoint '%s': %s", collector_name, exc)

    def set_status(self, session: Session, collector_name: str, status: str) -> None:
        """Оновлює статус контрольної точки (idle, running, paused, completed, error)."""
        checkpoint = self.get_or_create_checkpoint(session, collector_name)
        checkpoint.status = status
        session.flush()
