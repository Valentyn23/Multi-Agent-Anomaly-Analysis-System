"""Головний оркестратор модуля збору даних Prozorro (ProzorroCollector)."""

import logging
import time
from typing import Any, Dict, Optional, Sequence, Set

from sqlalchemy.orm import Session, sessionmaker

from src.collectors.checkpoint import CheckpointManager
from src.collectors.exceptions import ResourceNotFoundError
from src.collectors.mapper import EntityMapper
from src.collectors.normalizer import DataNormalizer
from src.collectors.pagination import PaginationManager
from src.collectors.parser import TenderParser
from src.collectors.prozorro_client import ProzorroClient
from src.database.graph_projection import project_postgres_to_neo4j
from src.database.neo4j import get_neo4j_session
from src.database.postgres import get_session_factory
from src.features.feature_pipeline import FeaturePipeline

logger = logging.getLogger(__name__)


class ProzorroCollector:
    """Оркестратор отримання, валідації, збереження та графової синхронізації даних Prozorro."""

    def __init__(
        self,
        client: Optional[ProzorroClient] = None,
        session_factory: Optional[sessionmaker] = None,
        checkpoint_name: str = "prozorro_tenders_main",
        auto_sync_neo4j: bool = False,
    ) -> None:
        self.client = client or ProzorroClient()
        self.session_factory = session_factory or get_session_factory()
        self.checkpoint_manager = CheckpointManager()
        self.checkpoint_name = checkpoint_name
        self.auto_sync_neo4j = auto_sync_neo4j

    def collect_tender_by_id(
        self,
        tender_uuid: str,
        project_to_neo4j: bool = False,
    ) -> Dict[str, Any]:
        """Завантажує та ідемпотентно зберігає одну закупівлю за її UUID."""
        payload = self.client.get_tender_details(tender_uuid)
        parsed = TenderParser.parse_tender_payload(payload)

        session: Session = self.session_factory()
        try:
            stats = EntityMapper.save_parsed_tender(session, parsed)
            session.commit()
            logger.info(
                "Збережено %s: lots=%d, bids=%d, contracts=%d",
                stats["prozorro_id"],
                stats["lots_count"],
                stats["bids_count"],
                stats["contracts_count"],
            )
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

        if project_to_neo4j or self.auto_sync_neo4j:
            self.sync_to_graph()

        return stats

    @staticmethod
    def _normalize_cpv_prefixes(cpv_prefixes: Optional[Sequence[str] | str]) -> tuple[str, ...]:
        if not cpv_prefixes:
            return ()
        raw_items = cpv_prefixes.split(",") if isinstance(cpv_prefixes, str) else list(cpv_prefixes)
        cleaned = [str(item).strip() for item in raw_items if str(item).strip()]
        return tuple(dict.fromkeys(cleaned))

    @staticmethod
    def _normalize_edrpou_filter(edrpous: Optional[Sequence[str] | str]) -> Set[str]:
        if not edrpous:
            return set()
        raw_items = edrpous.split(",") if isinstance(edrpous, str) else list(edrpous)
        result: Set[str] = set()
        for item in raw_items:
            norm = DataNormalizer.normalize_edrpou(item)
            if norm:
                result.add(norm)
        return result

    def _process_feed_page(
        self,
        session: Session,
        feed_page: Dict[str, Any],
        only_competitive_completed: bool = False,
        max_to_save: Optional[int] = None,
        cpv_prefixes: Optional[Sequence[str] | str] = None,
        procuring_entity_edrpous: Optional[Sequence[str] | str] = None,
    ) -> Dict[str, Any]:
        """Обробляє одну сторінку стрічки в межах активної транзакції PostgreSQL."""
        items = feed_page.get("data") or []
        next_offset_raw = (feed_page.get("next_page") or {}).get("offset")
        next_offset = str(next_offset_raw) if next_offset_raw else None

        norm_cpv = self._normalize_cpv_prefixes(cpv_prefixes)
        norm_edrpous = self._normalize_edrpou_filter(procuring_entity_edrpous)

        saved_new = 0
        updated_existing = 0
        skipped_non_competitive = 0
        skipped_by_filter = 0
        lots_saved = 0
        bids_saved = 0
        contracts_saved = 0
        last_tender_uuid: Optional[str] = None
        last_date_modified = None

        for item in items:
            if max_to_save is not None and (saved_new + updated_existing) >= max_to_save:
                break
            tender_uuid = item.get("id")
            if not tender_uuid:
                continue
            if only_competitive_completed:
                item_status = str(item.get("status") or "").lower()
                item_method = str(item.get("procurementMethod") or "").lower()
                if item_status != "complete" or item_method not in ("open", "selective"):
                    skipped_non_competitive += 1
                    continue
            if norm_edrpous and isinstance(item.get("procuringEntity"), dict):
                feed_pe_id = ((item.get("procuringEntity") or {}).get("identifier") or {}).get("id")
                norm_feed_pe = DataNormalizer.normalize_edrpou(feed_pe_id)
                if norm_feed_pe and norm_feed_pe not in norm_edrpous:
                    skipped_by_filter += 1
                    continue
            try:
                payload = self.client.get_tender_details(tender_uuid)
                parsed = TenderParser.parse_tender_payload(payload)
                if only_competitive_completed and not parsed.get("bids"):
                    skipped_non_competitive += 1
                    continue
                if norm_cpv:
                    cpv_code = str((parsed.get("tender") or {}).get("cpv_code") or "").strip()
                    if not cpv_code or not any(cpv_code.startswith(pref) for pref in norm_cpv):
                        skipped_by_filter += 1
                        continue
                if norm_edrpous:
                    pe_edrpou = str((parsed.get("procuring_entity") or {}).get("edrpou") or "").strip()
                    if pe_edrpou not in norm_edrpous:
                        skipped_by_filter += 1
                        continue

                stats = EntityMapper.save_parsed_tender(session, parsed)

                if stats["is_update"]:
                    updated_existing += 1
                else:
                    saved_new += 1

                lots_saved += stats["lots_count"]
                bids_saved += stats["bids_count"]
                contracts_saved += stats["contracts_count"]
                last_tender_uuid = tender_uuid

                item_dt = DataNormalizer.normalize_datetime(item.get("dateModified"))
                if item_dt is not None:
                    last_date_modified = item_dt

            except ResourceNotFoundError:
                logger.warning("Закупівля %s повернула 404 Not Found — пропускаємо", tender_uuid)
                continue

        processed = saved_new + updated_existing
        if next_offset:
            self.checkpoint_manager.commit_progress(
                session=session,
                collector_name=self.checkpoint_name,
                offset_token=next_offset,
                last_date_modified=last_date_modified,
                last_tender_id=last_tender_uuid,
                increment_collected=processed,
                status="running",
            )

        return {
            "items_count": len(items),
            "next_offset": next_offset,
            "saved_new": saved_new,
            "updated_existing": updated_existing,
            "skipped_non_competitive": skipped_non_competitive,
            "skipped_by_filter": skipped_by_filter,
            "total_processed": processed,
            "lots_saved": lots_saved,
            "bids_saved": bids_saved,
            "contracts_saved": contracts_saved,
            "is_end_of_stream": len(items) == 0,
        }

    def collect_batch(
        self,
        limit: int = 10,
        offset: Optional[str] = None,
        forward: bool = True,
        project_to_neo4j: bool = False,
    ) -> Dict[str, Any]:
        """Атомарно завантажує та зберігає одну сторінку стрічки з оновленням checkpoint."""
        start_time = time.perf_counter()
        session: Session = self.session_factory()
        try:
            active_offset = (
                offset
                if offset is not None
                else self.checkpoint_manager.load_offset(session, self.checkpoint_name)
            )
            feed_page = self.client.get_tenders_page(
                offset=active_offset,
                limit=limit,
                descending=not forward,
            )
            result = self._process_feed_page(session, feed_page)
            session.commit()
            result["status"] = "success"
            result["offset_used"] = active_offset
            result["duration_seconds"] = round(time.perf_counter() - start_time, 2)
        except Exception as exc:
            session.rollback()
            self._record_failure(str(exc))
            raise
        finally:
            session.close()

        if project_to_neo4j or self.auto_sync_neo4j:
            self.sync_to_graph()

        return result

    def collect_stream(
        self,
        max_tenders: Optional[int] = 20,
        max_pages: Optional[int] = 5,
        page_size: int = 10,
        forward: bool = True,
        offset: Optional[str] = None,
        project_to_neo4j: bool = False,
        only_competitive_completed: bool = False,
        cpv_prefixes: Optional[Sequence[str] | str] = None,
        procuring_entity_edrpous: Optional[Sequence[str] | str] = None,
    ) -> Dict[str, Any]:
        """Інкрементально завантажує потік закупівель через PaginationManager із посторінковим commit."""
        start_time = time.perf_counter()
        norm_cpv = self._normalize_cpv_prefixes(cpv_prefixes)
        norm_edrpous = self._normalize_edrpou_filter(procuring_entity_edrpous)
        has_filters = bool(only_competitive_completed or norm_cpv or norm_edrpous)

        session: Session = self.session_factory()
        try:
            start_offset = (
                offset
                if offset is not None
                else self.checkpoint_manager.load_offset(session, self.checkpoint_name)
            )
            session.commit()
        finally:
            session.close()

        opt_fields: Optional[list[str]] = None
        if has_filters:
            opt_fields = ["status", "procurementMethod"]
            if norm_edrpous:
                opt_fields.append("procuringEntity")

        paginator = PaginationManager(
            client=self.client,
            batch_size=page_size,
            descending=not forward,
            opt_fields=opt_fields,
        )

        pages_processed = 0
        total_saved_new = 0
        total_updated = 0
        total_skipped = 0
        total_skipped_filter = 0
        total_lots = 0
        total_bids = 0
        total_contracts = 0

        for page in paginator.iter_feed(
            start_offset=start_offset,
            max_pages=max_pages,
            max_items=None if has_filters else max_tenders,
        ):
            remaining = None if max_tenders is None else max(0, max_tenders - (total_saved_new + total_updated))
            if remaining == 0:
                break
            page_session: Session = self.session_factory()
            try:
                res = self._process_feed_page(
                    page_session,
                    page,
                    only_competitive_completed=only_competitive_completed,
                    max_to_save=remaining,
                    cpv_prefixes=norm_cpv,
                    procuring_entity_edrpous=norm_edrpous,
                )
                page_session.commit()
            except Exception as exc:
                page_session.rollback()
                self._record_failure(str(exc))
                raise
            finally:
                page_session.close()

            pages_processed += 1
            total_saved_new += res["saved_new"]
            total_updated += res["updated_existing"]
            total_skipped += res.get("skipped_non_competitive", 0)
            total_skipped_filter += res.get("skipped_by_filter", 0)
            total_lots += res["lots_saved"]
            total_bids += res["bids_saved"]
            total_contracts += res["contracts_saved"]

            if max_tenders is not None and (total_saved_new + total_updated) >= max_tenders:
                break

        # Фіксуємо статус completed для контрольної точки
        done_session: Session = self.session_factory()
        try:
            self.checkpoint_manager.set_status(done_session, self.checkpoint_name, "completed")
            done_session.commit()
        finally:
            done_session.close()

        graph_stats = None
        if project_to_neo4j or self.auto_sync_neo4j:
            graph_stats = self.sync_to_graph()

        return {
            "status": "completed",
            "pages_processed": pages_processed,
            "total_tenders_saved_new": total_saved_new,
            "total_tenders_updated": total_updated,
            "total_tenders_skipped": total_skipped,
            "total_tenders_skipped_by_filter": total_skipped_filter,
            "total_tenders_processed": total_saved_new + total_updated,
            "total_lots": total_lots,
            "total_bids": total_bids,
            "total_contracts": total_contracts,
            "duration_seconds": round(time.perf_counter() - start_time, 2),
            "graph_stats": graph_stats,
        }

    def collect_targeted_tenders(
        self,
        max_tenders: int = 300,
        max_pages: int = 150,
        page_size: int = 100,
        cpv_prefixes: Optional[Sequence[str] | str] = None,
        procuring_entity_edrpous: Optional[Sequence[str] | str] = None,
        forward: bool = False,
        offset: Optional[str] = None,
        reset_checkpoint: bool = False,
        only_competitive_completed: bool = True,
        recompute_features: bool = True,
        project_to_neo4j: bool = True,
    ) -> Dict[str, Any]:
        """Цільовий пакетний збір конкурентних торгів за CPV/ЄДРПОУ з оновленням ознак і графа."""
        if reset_checkpoint and offset is None:
            session: Session = self.session_factory()
            try:
                cp = self.checkpoint_manager.get_or_create_checkpoint(session, self.checkpoint_name)
                cp.offset_token = None
                cp.last_error = None
                cp.status = "idle"
                session.commit()
            finally:
                session.close()

        collect_stats = self.collect_stream(
            max_tenders=max_tenders,
            max_pages=max_pages,
            page_size=page_size,
            forward=forward,
            offset=offset,
            project_to_neo4j=False if recompute_features else project_to_neo4j,
            only_competitive_completed=only_competitive_completed,
            cpv_prefixes=cpv_prefixes,
            procuring_entity_edrpous=procuring_entity_edrpous,
        )

        feature_stats: Optional[Dict[str, Any]] = None
        if recompute_features:
            pipeline = FeaturePipeline(session_factory=self.session_factory)
            feature_stats = pipeline.run(sync_to_neo4j=project_to_neo4j)

        return {
            "status": "completed",
            "checkpoint_name": self.checkpoint_name,
            "cpv_prefixes": list(self._normalize_cpv_prefixes(cpv_prefixes)),
            "procuring_entity_edrpous": sorted(self._normalize_edrpou_filter(procuring_entity_edrpous)),
            "collected": collect_stats,
            "features": feature_stats,
        }

    def _record_failure(self, err_msg: str) -> None:
        err_session: Session = self.session_factory()
        try:
            self.checkpoint_manager.record_error(err_session, self.checkpoint_name, err_msg)
            err_session.commit()
        except Exception:
            err_session.rollback()
        finally:
            err_session.close()

    def sync_to_graph(self) -> Dict[str, int]:
        """Виконує ідемпотентну проекцію даних з PostgreSQL у Neo4j."""
        db_session: Session = self.session_factory()
        try:
            with get_neo4j_session() as neo4j_session:
                stats = project_postgres_to_neo4j(db_session, neo4j_session)
            db_session.commit()
            return stats
        except Exception:
            db_session.rollback()
            raise
        finally:
            db_session.close()
