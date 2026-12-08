"""Шар підготовки даних та сервісної бізнес-логіки для Plotly Dash дашборду (Етап 10)."""

from collections import defaultdict
from datetime import datetime, timezone
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import desc, func, select
from sqlalchemy.orm import sessionmaker

from src.agents.config import MultiAgentConfig
from src.agents.context import AnalysisContext
from src.agents.model import AnomalyAnalysisModel
from src.agents.reputation import AgentReputationRegistry, EntityKey, FeedbackTarget
from src.anomaly_detection.config import AnomalyDetectionConfig
from src.anomaly_detection.data_loader import (
    CompanyFeatureRecord,
    FeatureDataLoader,
    PairFeatureRecord,
)
from src.anomaly_detection.schemas import AnomalyDetectionResult
from src.collectors.collector import ProzorroCollector
from src.dashboard.explanation_builder import (
    build_human_explanation,
    build_mesa_justification,
    fetch_company_procurement_context,
    fetch_pair_procurement_context,
)
from src.dashboard.synthetic_benchmark import SyntheticBenchmarkDataset, build_synthetic_benchmark
from src.database.health import check_data_services_health
from src.database.models import (
    Address,
    AgentReputationHistory,
    AnalysisRun,
    AnomalyDetection,
    Bid,
    Company,
    CompanyFeatures,
    CompanyOfficer,
    CompanyPairFeatures,
    ConsensusEvent,
    Contract,
    Lot,
    Person,
    Tender,
)
from src.database.neo4j import get_neo4j_session
from src.database.postgres import get_session_factory
from src.experiments.comparator import ExperimentComparator
from src.experiments.runner import ExperimentRunner
from src.experiments.schemas import (
    ExecutionMode,
    ExperimentRunResult,
    IndividualDetectorKind,
    StaticEnsembleMethod,
)
from src.features.feature_pipeline import FeaturePipeline

logger = logging.getLogger(__name__)


def format_entity_key(
    entity_type: str,
    entity_id: Optional[int],
    company_a_id: Optional[int],
    company_b_id: Optional[int],
) -> str:
    if entity_type == "company" and entity_id is not None:
        return f"company:{int(entity_id)}"
    if entity_type == "company_pair" and company_a_id is not None and company_b_id is not None:
        a_id, b_id = sorted((int(company_a_id), int(company_b_id)))
        return f"company_pair:{a_id}:{b_id}"
    return f"{entity_type}:unknown"


def parse_entity_key(key_str: str) -> Optional[EntityKey]:
    parts = key_str.split(":")
    if parts[0] == "company" and len(parts) == 2:
        return ("company", (int(parts[1]),))
    if parts[0] == "company_pair" and len(parts) == 3:
        a_id, b_id = sorted((int(parts[1]), int(parts[2])))
        return ("company_pair", (a_id, b_id))
    return None


class DashboardDataService:
    """Агрегує дані з PostgreSQL, Neo4j, Redis та модулів ML/Mesa для вебдашборду."""

    def __init__(
        self,
        session_factory: Optional[sessionmaker] = None,
        neo4j_session_ctx: Callable[..., Any] = get_neo4j_session,
        health_checker: Callable[[], Any] = check_data_services_health,
        reputation_registry: Optional[AgentReputationRegistry] = None,
        agent_config: Optional[MultiAgentConfig] = None,
        detection_config: Optional[AnomalyDetectionConfig] = None,
    ) -> None:
        self.session_factory = session_factory or get_session_factory()
        self.neo4j_session_ctx = neo4j_session_ctx
        self.health_checker = health_checker
        self.agent_config = agent_config or MultiAgentConfig()
        self.detection_config = detection_config or AnomalyDetectionConfig()
        if reputation_registry is not None:
            self.reputation_registry = reputation_registry
        else:
            self.reputation_registry = AgentReputationRegistry(
                config=self.agent_config.reputation,
                initial_weights=self.agent_config.fusion.weights,
            )
            self._restore_reputation_from_db()

    def _restore_reputation_from_db(self) -> None:
        """Відновлює останній стан довіри агентів із `agent_reputation_history` (`expert_dashboard`)."""
        session = None
        try:
            session = self.session_factory()
            rows = session.execute(
                select(AgentReputationHistory)
                .where(AgentReputationHistory.feedback_source == "expert_dashboard")
                .order_by(AgentReputationHistory.id)
            ).scalars().all()
            if not rows:
                return
            for h in rows:
                if h.agent_name in self.reputation_registry.trust_scores:
                    self.reputation_registry.trust_scores[h.agent_name] = float(h.new_trust_score)
                    if h.anomaly_type:
                        self.reputation_registry.type_trust_scores[(h.agent_name, str(h.anomaly_type))] = float(
                            h.new_trust_score
                        )
            self.reputation_registry.weights = self.reputation_registry._normalize_weights(
                self.reputation_registry.trust_scores
            )
        except Exception:
            # У unit-тестах із моками або без активної БД безпечно залишаємо початкові 0.50
            pass
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass

    def get_system_overview(self) -> Dict[str, Any]:
        """Повертає стан здоров'я БД, лічильники датасету та історію останніх `AnalysisRun`."""
        services_info: List[Dict[str, Any]] = []
        all_ok = False
        try:
            health = self.health_checker()
            all_ok = bool(health.all_available)
            for name, srv in health.services.items():
                services_info.append(
                    {
                        "name": name,
                        "is_available": bool(srv.is_available),
                        "latency_ms": round(float(srv.latency_ms), 2),
                        "details": str(srv.details),
                    }
                )
        except Exception as exc:
            services_info.append(
                {"name": "health_check", "is_available": False, "latency_ms": 0.0, "details": str(exc)}
            )

        counts = {
            "tenders": 0,
            "lots": 0,
            "companies": 0,
            "company_features": 0,
            "company_pair_features": 0,
            "analysis_runs": 0,
        }
        runs_history: List[Dict[str, Any]] = []
        db_error: Optional[str] = None

        session = self.session_factory()
        try:
            counts["tenders"] = int(session.scalar(select(func.count(Tender.id))) or 0)
            counts["lots"] = int(session.scalar(select(func.count(Lot.id))) or 0)
            counts["companies"] = int(session.scalar(select(func.count(Company.id))) or 0)
            counts["company_features"] = int(session.scalar(select(func.count(CompanyFeatures.id))) or 0)
            counts["company_pair_features"] = int(session.scalar(select(func.count(CompanyPairFeatures.id))) or 0)
            counts["analysis_runs"] = int(session.scalar(select(func.count(AnalysisRun.id))) or 0)

            recent_runs = session.execute(
                select(AnalysisRun).order_by(desc(AnalysisRun.id)).limit(25)
            ).scalars().all()
            for r in recent_runs:
                runs_history.append(
                    {
                        "id": r.id,
                        "run_uuid": r.run_uuid,
                        "execution_mode": r.execution_mode,
                        "sub_mode": r.sub_mode or "-",
                        "status": r.status,
                        "total_entities_analyzed": r.total_entities_analyzed,
                        "total_anomalies_detected": r.total_anomalies_detected,
                        "reverification_count": r.reverification_count,
                        "failed_agents_count": r.failed_agents_count,
                        "runtime_seconds": round(float(r.runtime_seconds), 4) if r.runtime_seconds is not None else None,
                        "started_at": r.started_at.strftime("%Y-%m-%d %H:%M:%S") if r.started_at else "-",
                    }
                )
        except Exception as exc:
            db_error = f"{type(exc).__name__}: {exc}"
        finally:
            session.close()

        min_required = int(self.detection_config.isolation_forest.min_companies)
        sample_warning = None
        if counts["company_features"] < min_required:
            sample_warning = (
                f"У PostgreSQL зараз {counts['company_features']} записів company_features "
                f"(для ML та Z-score необхідно >= {min_required}). "
                "За малого датасету ML/Z-score чесно повертають статус insufficient_data."
            )

        return {
            "all_services_available": all_ok,
            "services": services_info,
            "counts": counts,
            "runs_history": runs_history,
            "db_error": db_error,
            "sample_warning": sample_warning,
        }

    def collect_prozorro_sample_and_recompute(self, max_tenders: int = 15) -> Dict[str, Any]:
        """Завжди завантажує завершені конкурентні торги Prozorro зі ставками та оновлює ознаки."""
        collector = ProzorroCollector(session_factory=self.session_factory, auto_sync_neo4j=False)
        collect_stats = collector.collect_stream(
            max_tenders=max(1, int(max_tenders)),
            max_pages=10,
            page_size=50,
            forward=False,
            project_to_neo4j=True,
            only_competitive_completed=True,
        )
        feat_stats = self.recompute_features(sync_to_neo4j=False)
        return {
            "status": "completed",
            "collected": collect_stats,
            "features": feat_stats,
        }

    def recompute_features(self, sync_to_neo4j: bool = True) -> Dict[str, Any]:
        """Перераховує ознаки Етапу 6 (`company_features` і `company_pair_features`)."""
        pipeline = FeaturePipeline(session_factory=self.session_factory)
        return pipeline.run(sync_to_neo4j=sync_to_neo4j)

    @staticmethod
    def _compact_company_name(name: str, max_len: int = 34) -> str:
        cleaned = name or ""
        cleaned = re.sub(r"товариство\s+з\s+обмеженою\s+відповідальністю", "ТОВ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"приватне\s+підприємство", "ПП", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"фізична\s+особа\s*[-–—]?\s*підприємець", "ФОП", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned.strip())
        return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1] + "…"

    def _build_company_labels(
        self,
        companies: List[CompanyFeatureRecord],
        pairs: List[PairFeatureRecord],
    ) -> Dict[str, str]:
        labels: Dict[str, str] = {}
        name_by_id = {c.company_id: f"{c.name} (ЄДРПОУ {c.edrpou})" for c in companies}
        short_by_id = {c.company_id: self._compact_company_name(c.name) for c in companies}
        for c in companies:
            labels[f"company:{c.company_id}"] = name_by_id[c.company_id]
        for p in pairs:
            a_id, b_id = sorted((int(p.company_a_id), int(p.company_b_id)))
            short_a = short_by_id.get(a_id, p.edrpou_a)
            short_b = short_by_id.get(b_id, p.edrpou_b)
            labels[f"company_pair:{a_id}:{b_id}"] = f"Пара: {short_a} ({p.edrpou_a}) ↔ {short_b} ({p.edrpou_b})"
        return labels

    @staticmethod
    def _fetch_latest_tender_dates(session) -> Dict[int, Tuple[str, int]]:
        """Повертає для кожного company_id пару `(latest_tender_iso, max_tender_id)`."""
        latest: Dict[int, Tuple[str, int]] = {}
        try:
            bid_rows = session.execute(
                select(Bid.company_id, func.max(Tender.date_created), func.max(Tender.id))
                .join(Tender, Bid.tender_id == Tender.id)
                .group_by(Bid.company_id)
            ).all()
            for cid, max_dt, max_tid in bid_rows:
                if cid is not None:
                    iso = max_dt.isoformat() if max_dt is not None else ""
                    latest[int(cid)] = (iso, int(max_tid or 0))

            ctr_rows = session.execute(
                select(Contract.supplier_company_id, func.max(Tender.date_created), func.max(Tender.id))
                .join(Tender, Contract.tender_id == Tender.id)
                .where(Contract.supplier_company_id.is_not(None))
                .group_by(Contract.supplier_company_id)
            ).all()
            for cid, max_dt, max_tid in ctr_rows:
                if cid is not None:
                    iso = max_dt.isoformat() if max_dt is not None else ""
                    cand = (iso, int(max_tid or 0))
                    prev = latest.get(int(cid))
                    if prev is None or cand > prev:
                        latest[int(cid)] = cand
        except Exception:
            pass
        return latest

    @staticmethod
    def _sort_entity_rows_newest_first(
        entity_rows: List[Dict[str, Any]],
        latest_by_company: Dict[int, Tuple[str, int]],
    ) -> None:
        """Сортує список сутностей Вкладки 2 від найновіших торгів до старіших."""
        def _sort_key(row: Dict[str, Any]) -> Tuple[str, int, int]:
            if row.get("entity_type") == "company" and row.get("entity_id") is not None:
                dt_iso, tid = latest_by_company.get(int(row["entity_id"]), ("", 0))
                row["latest_tender_date"] = dt_iso[:10] if dt_iso else ""
                return (dt_iso, tid, int(row["entity_id"]))
            ca = row.get("company_a_id")
            cb = row.get("company_b_id")
            cand_a = latest_by_company.get(int(ca), ("", 0)) if ca is not None else ("", 0)
            cand_b = latest_by_company.get(int(cb), ("", 0)) if cb is not None else ("", 0)
            dt_iso, tid = max(cand_a, cand_b)
            row["latest_tender_date"] = dt_iso[:10] if dt_iso else ""
            return (dt_iso, tid, max(int(ca or 0), int(cb or 0)))

        entity_rows.sort(key=_sort_key, reverse=True)

    def _run_result_to_payload(
        self,
        res: ExperimentRunResult,
        source: str,
        labels: Dict[str, str],
        consensus_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        # Групуємо сирі результати детекторів/агентів по ключу сутності
        per_entity_detectors: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for det_name, det_list in res.detector_results.items():
            for d in det_list:
                ekey = format_entity_key(d.entity_type, d.entity_id, d.company_a_id, d.company_b_id)
                per_entity_detectors[ekey][det_name] = {
                    "detector_name": d.detector_name,
                    "anomaly_score": round(float(d.anomaly_score), 6),
                    "is_anomaly": bool(d.is_anomaly),
                    "status": d.status,
                    "reason": d.reason,
                    "details": dict(d.details),
                }

        consensus_by_key: Dict[str, Dict[str, Any]] = {}
        for ev in consensus_events or []:
            ekey = format_entity_key(
                str(ev.get("entity_type", "company")),
                ev.get("entity_id"),
                ev.get("company_a_id"),
                ev.get("company_b_id"),
            )
            consensus_by_key[ekey] = ev

        entity_rows: List[Dict[str, Any]] = []
        for pred in res.predictions:
            ekey = format_entity_key(pred.entity_type, pred.entity_id, pred.company_a_id, pred.company_b_id)
            details = dict(pred.details)
            entity_rows.append(
                {
                    "entity_key": ekey,
                    "entity_type": pred.entity_type,
                    "entity_id": pred.entity_id,
                    "company_a_id": pred.company_a_id,
                    "company_b_id": pred.company_b_id,
                    "label": labels.get(ekey, ekey),
                    "score": round(float(pred.score), 4),
                    "is_anomaly": bool(pred.is_anomaly),
                    "risk_level": pred.risk_level,
                    "status": pred.status,
                    "agreement_ratio": details.get("agreement_ratio"),
                    "inferred_anomaly_type": details.get("inferred_anomaly_type"),
                    "normalized_scores": details.get("normalized_scores", {}),
                    "applied_trust_scores": details.get("applied_trust_scores", {}),
                    "effective_weights": details.get("effective_weights", {}),
                    "reverified_agents": details.get("reverified_agents", []),
                    "reason": pred.reason,
                    "detector_breakdown": per_entity_detectors.get(ekey, {}),
                    "consensus_event": consensus_by_key.get(ekey),
                }
            )

        return {
            "source": source,
            "is_synthetic": source == "synthetic",
            "analysis_run_id": res.analysis_run_id,
            "run_uuid": res.run_uuid,
            "mode": res.mode,
            "sub_mode": res.sub_mode,
            "status": res.status,
            "runtime_seconds": res.runtime_seconds,
            "total_entities": res.total_entities,
            "anomalies_detected": res.anomalies_detected,
            "reverification_count": res.reverification_count,
            "failed_detectors_count": res.failed_detectors_count,
            "errors": dict(res.errors),
            "config_snapshot": dict(res.config_snapshot),
            "entity_rows": entity_rows,
            "consensus_events": list(consensus_events or []),
        }

    def execute_analysis(
        self,
        source: str,
        mode: ExecutionMode,
        detector: IndividualDetectorKind = "isolation_forest",
        ensemble_method: StaticEnsembleMethod = "averaging",
        min_votes: int = 2,
        anomaly_threshold: float = 0.35,
        synthetic_seed: int = 42,
        sensitivity_preset: str = "standard",
    ) -> Dict[str, Any]:
        """Запускає аналіз у вибраному режимі на реальній БД або `[SYNTHETIC BENCHMARK]`."""
        det_cfg = self.detection_config
        ag_cfg = self.agent_config
        if sensitivity_preset == "small_dataset":
            det_cfg = self.detection_config.model_copy(
                update={
                    "graph": self.detection_config.graph.model_copy(
                        update={
                            "min_co_participations": 1,
                            "min_company_participations_for_pair": 1,
                            "min_company_participations_for_repeat": 2,
                        }
                    )
                }
            )
            ag_cfg = self.agent_config.model_copy(
                update={
                    "behavioral": self.agent_config.behavioral.model_copy(
                        update={"min_participations": 2}
                    )
                }
            )

        runner = ExperimentRunner(
            detection_config=det_cfg,
            agent_config=ag_cfg,
            reputation_registry=self.reputation_registry,
            session_factory=self.session_factory,
        )

        if source == "synthetic":
            bench: SyntheticBenchmarkDataset = build_synthetic_benchmark(seed=synthetic_seed)
            companies = bench.test_companies
            pairs = bench.test_pairs
            train_companies = bench.train_companies
            save_to_db = False
        else:
            loader = FeatureDataLoader(session_factory=self.session_factory)
            companies, pairs = loader.load_all()
            train_companies = None
            save_to_db = True

        labels = self._build_company_labels(companies, pairs)

        res = runner.run(
            mode=mode,
            detector=detector,
            ensemble_method=ensemble_method,
            min_votes=int(min_votes),
            anomaly_threshold=float(anomaly_threshold),
            companies=companies,
            pairs=pairs,
            train_companies=train_companies,
            save=save_to_db,
        )

        consensus_events: List[Dict[str, Any]] = []
        if res.analysis_run_id is not None and save_to_db:
            consensus_events = self._fetch_consensus_events_from_db(res.analysis_run_id)
        elif mode == "adaptive_mesa" and source == "synthetic":
            # Для синтетичного не-БД запуску перевикористаємо фактичні події з поточного контексту
            ctx = AnalysisContext(
                company_features=companies,
                pair_features=pairs,
                train_company_features=train_companies,
                config=ag_cfg,
                detection_config=det_cfg,
                reputation_registry=self.reputation_registry,
            )
            AnomalyAnalysisModel(context=ctx).step()
            consensus_events = [ev.model_dump() for ev in ctx.consensus_events]

        payload = self._run_result_to_payload(
            res=res,
            source=source,
            labels=labels,
            consensus_events=consensus_events,
        )
        if source == "database":
            s_dates = self.session_factory()
            try:
                latest_map = self._fetch_latest_tender_dates(s_dates)
                self._sort_entity_rows_newest_first(payload["entity_rows"], latest_map)
            finally:
                s_dates.close()
        return payload

    def _fetch_consensus_events_from_db(self, analysis_run_id: Optional[int] = None) -> List[Dict[str, Any]]:
        session = self.session_factory()
        try:
            stmt = select(ConsensusEvent).order_by(desc(ConsensusEvent.id))
            if analysis_run_id is not None:
                stmt = stmt.where(ConsensusEvent.analysis_run_id == analysis_run_id)
            else:
                stmt = stmt.limit(50)
            rows = session.execute(stmt).scalars().all()
            return [
                {
                    "id": ev.id,
                    "analysis_run_id": ev.analysis_run_id,
                    "entity_type": ev.entity_type,
                    "entity_id": ev.company_id,
                    "company_a_id": ev.company_a_id,
                    "company_b_id": ev.company_b_id,
                    "entity_key": format_entity_key(ev.entity_type, ev.company_id, ev.company_a_id, ev.company_b_id),
                    "round_number": ev.round_number,
                    "trigger_reason": ev.trigger_reason,
                    "target_agents": ev.target_agents or [],
                    "initial_scores": ev.initial_scores or {},
                    "reverified_scores": ev.reverified_scores or {},
                    "resolved_status": ev.resolved_status,
                }
                for ev in rows
            ]
        except Exception:
            return []
        finally:
            session.close()

    def load_saved_run(self, analysis_run_id: int) -> Optional[Dict[str, Any]]:
        """Завантажує збережений `AnalysisRun` із PostgreSQL у єдиний формат дашборду."""
        session = self.session_factory()
        try:
            run_obj = session.get(AnalysisRun, int(analysis_run_id))
            if run_obj is None:
                return None

            detections = session.execute(
                select(AnomalyDetection)
                .where(AnomalyDetection.analysis_run_id == run_obj.id)
                .order_by(AnomalyDetection.id)
            ).scalars().all()

            company_rows = session.execute(
                select(Company.id, Company.name, Company.edrpou)
            ).all()
            companies_map = {cid: f"{name} (ЄДРПОУ {edrpou})" for cid, name, edrpou in company_rows}
            short_name_by_id = {cid: self._compact_company_name(name) for cid, name, _edrpou in company_rows}
            edrpou_by_id = {cid: edrpou for cid, _name, edrpou in company_rows}

            grouped_all: Dict[str, List[AnomalyDetection]] = defaultdict(list)
            for d in detections:
                eid = d.company_id if d.entity_type == "company" else d.company_pair_id
                ekey = format_entity_key(d.entity_type, eid, d.company_a_id, d.company_b_id)
                grouped_all[ekey].append(d)

            consensus_events = self._fetch_consensus_events_from_db(run_obj.id)
            consensus_by_key = {ev["entity_key"]: ev for ev in consensus_events}

            entity_rows: List[Dict[str, Any]] = []
            for ekey, items in grouped_all.items():
                # Визначаємо підсумковий запис залежно від режиму запуску
                primary = next(
                    (
                        x
                        for x in items
                        if x.detector_name == "fusion_agent" or x.detector_name.startswith("static_ensemble_")
                    ),
                    items[-1],
                )
                det_breakdown: Dict[str, Dict[str, Any]] = {}
                for x in items:
                    is_rev = bool((x.details or {}).get("reverification"))
                    key_name = f"{x.detector_name} (reverify)" if is_rev else x.detector_name
                    det_breakdown[key_name] = {
                        "detector_name": x.detector_name,
                        "anomaly_score": round(float(x.anomaly_score), 6),
                        "is_anomaly": bool(x.is_anomaly),
                        "status": x.status,
                        "reason": x.reason,
                        "details": dict(x.details or {}),
                    }

                details = dict(primary.details or {})
                if primary.entity_type == "company" and primary.company_id is not None:
                    label = companies_map.get(primary.company_id, ekey)
                else:
                    a_e = edrpou_by_id.get(primary.company_a_id, str(primary.company_a_id))
                    b_e = edrpou_by_id.get(primary.company_b_id, str(primary.company_b_id))
                    a_n = short_name_by_id.get(primary.company_a_id, a_e)
                    b_n = short_name_by_id.get(primary.company_b_id, b_e)
                    label = f"Пара: {a_n} ({a_e}) ↔ {b_n} ({b_e})"

                risk_lvl = details.get("risk_level")
                if not risk_lvl:
                    risk_lvl = "insufficient_data" if primary.status != "success" else ("high" if primary.is_anomaly else "low")

                entity_rows.append(
                    {
                        "entity_key": ekey,
                        "entity_type": primary.entity_type,
                        "entity_id": primary.company_id if primary.entity_type == "company" else primary.company_pair_id,
                        "company_a_id": primary.company_a_id,
                        "company_b_id": primary.company_b_id,
                        "label": label,
                        "score": round(float(primary.anomaly_score), 4),
                        "is_anomaly": bool(primary.is_anomaly),
                        "risk_level": risk_lvl,
                        "status": primary.status,
                        "agreement_ratio": details.get("agreement_ratio"),
                        "inferred_anomaly_type": details.get("inferred_anomaly_type"),
                        "normalized_scores": details.get("normalized_scores", {}),
                        "applied_trust_scores": details.get("applied_trust_scores", {}),
                        "effective_weights": details.get("effective_weights", {}),
                        "reverified_agents": details.get("reverified_agents", []),
                        "reason": primary.reason,
                        "detector_breakdown": det_breakdown,
                        "consensus_event": consensus_by_key.get(ekey),
                    }
                )

            latest_map = self._fetch_latest_tender_dates(session)
            self._sort_entity_rows_newest_first(entity_rows, latest_map)

            return {
                "source": "database",
                "is_synthetic": False,
                "analysis_run_id": run_obj.id,
                "run_uuid": run_obj.run_uuid,
                "mode": run_obj.execution_mode,
                "sub_mode": run_obj.sub_mode or "-",
                "status": run_obj.status,
                "runtime_seconds": run_obj.runtime_seconds or 0.0,
                "total_entities": run_obj.total_entities_analyzed,
                "anomalies_detected": run_obj.total_anomalies_detected,
                "reverification_count": run_obj.reverification_count,
                "failed_agents_count": run_obj.failed_agents_count,
                "errors": {},
                "config_snapshot": {},
                "entity_rows": entity_rows,
                "consensus_events": consensus_events,
            }
        finally:
            session.close()

    def get_reputation_and_consensus_state(
        self,
        current_run_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Повертає актуальну репутацію `trust_score`, `type_trust_scores`, історію змін і `ConsensusEvent`."""
        history_rows: List[Dict[str, Any]] = []
        consensus_rows: List[Dict[str, Any]] = []

        session = self.session_factory()
        try:
            db_hist = session.execute(
                select(AgentReputationHistory).order_by(AgentReputationHistory.id).limit(200)
            ).scalars().all()
            for h in db_hist:
                history_rows.append(
                    {
                        "id": h.id,
                        "analysis_run_id": h.analysis_run_id,
                        "agent_name": h.agent_name,
                        "anomaly_type": h.anomaly_type or "-",
                        "previous_trust_score": round(float(h.previous_trust_score), 4),
                        "new_trust_score": round(float(h.new_trust_score), 4),
                        "previous_weight": round(float(h.previous_weight), 4),
                        "new_weight": round(float(h.new_weight), 4),
                        "feedback_source": h.feedback_source,
                        "reason": h.reason,
                    }
                )
        except Exception:
            pass
        finally:
            session.close()

        # Додаємо ще не збережені у БД оновлення з поточного реєстру в пам'яті
        for h_rec in self.reputation_registry.get_unpersisted_history():
            history_rows.append(
                {
                    "id": None,
                    "analysis_run_id": None,
                    "agent_name": h_rec.agent_name,
                    "anomaly_type": h_rec.anomaly_type or "-",
                    "previous_trust_score": round(float(h_rec.previous_trust_score), 4),
                    "new_trust_score": round(float(h_rec.new_trust_score), 4),
                    "previous_weight": round(float(h_rec.previous_weight), 4),
                    "new_weight": round(float(h_rec.new_weight), 4),
                    "feedback_source": h_rec.feedback_source,
                    "reason": h_rec.reason,
                }
            )

        if current_run_payload and current_run_payload.get("is_synthetic"):
            consensus_rows = list(current_run_payload.get("consensus_events") or [])
        else:
            run_id = current_run_payload.get("analysis_run_id") if current_run_payload else None
            consensus_rows = self._fetch_consensus_events_from_db(run_id)

        type_trusts = [
            {"agent_name": agent, "anomaly_type": a_type, "trust_score": round(float(score), 4)}
            for (agent, a_type), score in sorted(self.reputation_registry.type_trust_scores.items())
        ]

        return {
            "trust_scores": dict(self.reputation_registry.trust_scores),
            "adaptive_weights": dict(self.reputation_registry.weights),
            "type_trust_scores": type_trusts,
            "history_rows": history_rows,
            "consensus_rows": consensus_rows,
        }

    def submit_expert_feedback(
        self,
        entity_key_str: str,
        decision: str,
        anomaly_type: Optional[str],
        current_run_payload: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Застосовує експертний фідбек (`ground_truth`) до `AgentReputationRegistry`."""
        ekey = parse_entity_key(entity_key_str)
        if ekey is None:
            return {"status": "error", "message": f"Некоректний ключ сутності: {entity_key_str}"}
        if not current_run_payload or not current_run_payload.get("entity_rows"):
            return {"status": "error", "message": "Немає активних результатів аналізу для подання зворотного зв'язку."}

        target_row = next(
            (r for r in current_run_payload["entity_rows"] if r["entity_key"] == entity_key_str),
            None,
        )
        if target_row is None:
            return {"status": "error", "message": f"Сутність {entity_key_str} не знайдено в поточному запуску."}

        is_true_anomaly = decision == "anomaly"
        clean_type = anomaly_type.strip() if anomaly_type and anomaly_type.strip() else None
        gt_val: FeedbackTarget = (is_true_anomaly, clean_type) if clean_type else is_true_anomaly

        breakdown: Dict[str, Dict[str, Any]] = target_row.get("detector_breakdown") or {}
        agent_results_map: Dict[str, List[AnomalyDetectionResult]] = {}

        # Відображаємо як агентні ключі (`behavioral_agent`, `isolation_forest_agent`, `statistical_agent`, `graph_agent`)
        alias_map = {
            "isolation_forest": "isolation_forest_agent",
            "graph_detector": "graph_agent",
        }
        for det_key, det_data in breakdown.items():
            raw_name = str(det_data.get("detector_name", det_key))
            if "(reverify)" in det_key or raw_name == "fusion_agent" or raw_name.startswith("static_ensemble"):
                continue
            agent_name = alias_map.get(raw_name, raw_name)
            if agent_name not in self.reputation_registry.DEFAULT_AGENTS:
                continue
            agent_results_map.setdefault(agent_name, []).append(
                AnomalyDetectionResult(
                    entity_type=target_row["entity_type"],
                    entity_id=target_row.get("entity_id"),
                    company_a_id=target_row.get("company_a_id"),
                    company_b_id=target_row.get("company_b_id"),
                    detector_name=agent_name,
                    anomaly_score=float(det_data.get("anomaly_score", 0.0)),
                    is_anomaly=bool(det_data.get("is_anomaly", False)),
                    status=det_data.get("status", "success"),
                    reason=str(det_data.get("reason", "feedback evaluation")),
                )
            )

        updates = self.reputation_registry.update_from_feedback(
            agent_results=agent_results_map,
            ground_truth={ekey: gt_val},
            feedback_source="expert_dashboard",
        )
        if not updates:
            return {
                "status": "no_changes",
                "message": "Жоден із 4 аналітичних агентів Mesa не мав валідного статусу 'success' по цій сутності.",
                "updates": [],
            }

        # Зберігаємо в agent_reputation_history, якщо запуск із реальної БД
        run_id = current_run_payload.get("analysis_run_id")
        if run_id is not None and not current_run_payload.get("is_synthetic"):
            session = self.session_factory()
            try:
                for u in self.reputation_registry.get_unpersisted_history():
                    session.add(
                        AgentReputationHistory(
                            analysis_run_id=int(run_id),
                            agent_name=u.agent_name,
                            anomaly_type=u.anomaly_type,
                            previous_trust_score=u.previous_trust_score,
                            new_trust_score=u.new_trust_score,
                            previous_weight=u.previous_weight,
                            new_weight=u.new_weight,
                            feedback_source=u.feedback_source,
                            reason=u.reason,
                        )
                    )
                session.commit()
                self.reputation_registry.mark_history_persisted()
            except Exception:
                session.rollback()
                logger.exception("Не вдалося зберегти експертний фідбек у PostgreSQL")
            finally:
                session.close()

        return {
            "status": "updated",
            "message": f"Оновлено довіру для {len(updates)} агентів ({'аномалія' if is_true_anomaly else 'норма'}).",
            "updates": [u.model_dump() for u in updates],
        }

    def get_network_graph_elements(
        self,
        source: str = "database",
        current_run_payload: Optional[Dict[str, Any]] = None,
        focus_entity_key: Optional[str] = None,
        synthetic_seed: int = 42,
        show_isolated: bool = False,
    ) -> Dict[str, Any]:
        """Формує вузли та ребра Cytoscape (з Neo4j, PostgreSQL або `[SYNTHETIC BENCHMARK]`)."""
        risk_lookup: Dict[str, str] = {}
        score_lookup: Dict[str, float] = {}
        if current_run_payload:
            for row in current_run_payload.get("entity_rows") or []:
                risk_lookup[row["entity_key"]] = row.get("risk_level", "low")
                score_lookup[row["entity_key"]] = float(row.get("score", 0.0))

        nodes_map: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        backend_used = "neo4j"

        def _short_label(name: str, max_len: int = 16) -> str:
            cleaned = name or ""
            cleaned = re.sub(r"товариство\s+з\s+обмеженою\s+відповідальністю", "ТОВ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"приватне\s+підприємство", "ПП", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"фізична\s+особа\s*[-–—]?\s*підприємець", "ФОП", cleaned, flags=re.IGNORECASE)
            cleaned = cleaned.replace('"', "").replace("«", "").replace("»", "").strip()
            cleaned = re.sub(r"\s+", " ", cleaned)
            return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1] + "…"

        def _ensure_company_node(
            cid: int,
            label: str,
            edrpou: str = "",
            wins: int = 0,
            contact_phone: Optional[str] = None,
            contact_email: Optional[str] = None,
        ) -> str:
            node_id = f"company:{cid}"
            if node_id not in nodes_map:
                risk = risk_lookup.get(node_id, "low")
                nodes_map[node_id] = {
                    "data": {
                        "id": node_id,
                        "label": _short_label(label),
                        "full_label": f"{label} (перемог: {wins})" if wins else label,
                        "edrpou": edrpou,
                        "contact_phone": contact_phone or "",
                        "contact_email": contact_email or "",
                        "node_type": "company",
                        "risk_level": risk,
                        "score": score_lookup.get(node_id, 0.0),
                        "wins": wins,
                        "node_size": min(22, 13 + wins * 2),
                    },
                    "classes": f"company risk-{risk}",
                }
            return node_id

        if source == "synthetic":
            backend_used = "synthetic"
            bench = build_synthetic_benchmark(seed=synthetic_seed)
            for c in bench.test_companies:
                _ensure_company_node(
                    c.company_id,
                    c.name.replace("[SYNTHETIC BENCHMARK] ", ""),
                    c.edrpou,
                    wins=int(c.total_wins),
                )
            for link in bench.synthetic_links:
                s_id = f"company:{link['source_id']}"
                t_id = f"company:{link['target_id']}"
                pair_key = format_entity_key("company_pair", None, int(link["source_id"]), int(link["target_id"]))
                p_risk = risk_lookup.get(pair_key, "medium")
                w = int(link.get("weight", 2))
                edges.append(
                    {
                        "data": {
                            "source": s_id,
                            "target": t_id,
                            "label": str(link["label"]),
                            "short_label": f"{w} торгів",
                            "edge_type": str(link["edge_type"]),
                            "edge_width": min(4.5, 1.4 + w * 0.4),
                            "risk_level": p_risk,
                        },
                        "classes": f"edge-co risk-{p_risk}",
                    }
                )
        else:
            # Спроба запиту напряму до Neo4j без null-попереджень 01G11
            try:
                with self.neo4j_session_ctx() as neo_s:
                    co_recs = neo_s.run(
                        """
                        MATCH (c1:Company)-[p1:PARTICIPATED_IN]->(t:Tender)<-[p2:PARTICIPATED_IN]-(c2:Company)
                        WHERE c1.id < c2.id
                        RETURN c1.id AS a_id, c2.id AS b_id, count(DISTINCT t) AS shared_tenders,
                               sum(CASE WHEN p1.is_winner THEN 1 ELSE 0 END) AS a_wins
                        ORDER BY shared_tenders DESC
                        """
                    ).data()
                    linked_cids: set[int] = set()
                    for rec in co_recs:
                        a_id, b_id = int(rec["a_id"]), int(rec["b_id"])
                        linked_cids.update((a_id, b_id))
                        shared = int(rec["shared_tenders"])
                        pair_key = format_entity_key("company_pair", None, a_id, b_id)
                        p_risk = risk_lookup.get(pair_key, "low")
                        edges.append(
                            {
                                "data": {
                                    "source": f"company:{a_id}",
                                    "target": f"company:{b_id}",
                                    "label": f"Спільні торги: {shared} (перемог A: {rec['a_wins']})",
                                    "short_label": f"{shared} торг." if shared > 1 else "1 торг",
                                    "edge_type": "CO_PARTICIPATED",
                                    "edge_width": min(4.5, 1.4 + shared * 0.5),
                                    "risk_level": p_risk,
                                },
                                "classes": f"edge-co risk-{p_risk}",
                            }
                        )

                    shared_addr = neo_s.run(
                        """
                        MATCH (c1:Company)-[:LOCATED_AT]->(a:Address)<-[:LOCATED_AT]-(c2:Company)
                        WHERE c1.id < c2.id
                        RETURN c1.id AS a_id, c2.id AS b_id, a.full_address AS addr
                        """
                    ).data()
                    for rec in shared_addr:
                        a_id, b_id = int(rec["a_id"]), int(rec["b_id"])
                        linked_cids.update((a_id, b_id))
                        edges.append(
                            {
                                "data": {
                                    "source": f"company:{a_id}",
                                    "target": f"company:{b_id}",
                                    "label": f"Спільна адреса: {rec.get('addr', '')}",
                                    "short_label": "Адреса",
                                    "edge_type": "SHARED_ADDRESS",
                                    "edge_width": 2.2,
                                    "risk_level": "medium",
                                },
                                "classes": "edge-affiliation",
                            }
                        )

                    shared_off = neo_s.run(
                        """
                        MATCH (c1:Company)<-[:DIRECTS]-(p:Person)-[:DIRECTS]->(c2:Company)
                        WHERE c1.id < c2.id
                        RETURN c1.id AS a_id, c2.id AS b_id, p.full_name AS person_name
                        """
                    ).data()
                    for rec in shared_off:
                        a_id, b_id = int(rec["a_id"]), int(rec["b_id"])
                        linked_cids.update((a_id, b_id))
                        edges.append(
                            {
                                "data": {
                                    "source": f"company:{a_id}",
                                    "target": f"company:{b_id}",
                                    "label": f"Спільний керівник: {rec.get('person_name', '')}",
                                    "short_label": "Керівник",
                                    "edge_type": "SHARED_OFFICER",
                                    "edge_width": 2.6,
                                    "risk_level": "high",
                                },
                                "classes": "edge-affiliation",
                            }
                        )

                    same_contacts = neo_s.run(
                        """
                        MATCH (c1:Company)-[sc:SAME_CONTACT]->(c2:Company)
                        WHERE c1.id < c2.id
                        RETURN c1.id AS a_id, c2.id AS b_id, sc.contact_type AS ctype, sc.contact_value AS cval
                        """
                    ).data()
                    for rec in same_contacts:
                        a_id, b_id = int(rec["a_id"]), int(rec["b_id"])
                        linked_cids.update((a_id, b_id))
                        ctype = str(rec.get("ctype") or "contact")
                        cval = str(rec.get("cval") or "")
                        ctype_ua = "телефон" if ctype == "telephone" else ("email" if ctype == "email" else "контакт")
                        edges.append(
                            {
                                "data": {
                                    "source": f"company:{a_id}",
                                    "target": f"company:{b_id}",
                                    "label": f"Спільний {ctype_ua}: {cval}",
                                    "short_label": "Телефон" if ctype == "telephone" else "Email",
                                    "edge_type": "SAME_CONTACT",
                                    "edge_width": 2.8,
                                    "risk_level": "high",
                                },
                                "classes": "edge-same-contact risk-high",
                            }
                        )

                    if linked_cids and not show_isolated:
                        comp_recs = neo_s.run(
                            """
                            MATCH (c:Company)
                            WHERE c.id IN $cids
                            RETURN c.id AS cid, c.name AS name, c.edrpou AS edrpou,
                                   c.contact_phone AS contact_phone, c.contact_email AS contact_email,
                                   COUNT { (c)-[:PARTICIPATED_IN {is_winner: true}]->(:Tender) } AS wins
                            """,
                            cids=sorted(linked_cids),
                        ).data()
                    else:
                        comp_recs = neo_s.run(
                            """
                            MATCH (c:Company)
                            RETURN c.id AS cid, c.name AS name, c.edrpou AS edrpou,
                                   c.contact_phone AS contact_phone, c.contact_email AS contact_email,
                                   COUNT { (c)-[:PARTICIPATED_IN {is_winner: true}]->(:Tender) } AS wins
                            ORDER BY wins DESC
                            """
                        ).data()
                    for rec in comp_recs:
                        if rec.get("cid") is not None:
                            wins = int(rec.get("wins") or 0)
                            _ensure_company_node(
                                int(rec["cid"]),
                                str(rec.get("name") or rec.get("edrpou") or f"Компанія #{rec['cid']}"),
                                str(rec.get("edrpou") or ""),
                                wins=wins,
                                contact_phone=rec.get("contact_phone"),
                                contact_email=rec.get("contact_email"),
                            )
            except Exception as exc:
                logger.warning("Neo4j граф недоступний (%s), fallback на PostgreSQL", exc)
                backend_used = "postgresql_fallback"
                nodes_map.clear()
                edges.clear()

            if not nodes_map:
                backend_used = "postgresql_fallback"
                session = self.session_factory()
                try:
                    top_pairs = session.execute(
                        select(CompanyPairFeatures)
                        .order_by(desc(CompanyPairFeatures.co_participation_count))
                    ).scalars().all()
                    pair_company_ids: set[int] = set()
                    for pf in top_pairs:
                        a_id, b_id = sorted((pf.company_a_id, pf.company_b_id))
                        pair_company_ids.update((a_id, b_id))
                        pair_key = format_entity_key("company_pair", None, a_id, b_id)
                        p_risk = risk_lookup.get(pair_key, "low")
                        cnt = int(pf.co_participation_count)
                        edges.append(
                            {
                                "data": {
                                    "source": f"company:{a_id}",
                                    "target": f"company:{b_id}",
                                    "label": f"Спільні торги: {cnt} (rate={pf.co_participation_rate:.2f})",
                                    "short_label": f"{cnt} торг." if cnt > 1 else "1 торг",
                                    "edge_type": "CO_PARTICIPATED",
                                    "edge_width": min(4.5, 1.4 + cnt * 0.5),
                                    "risk_level": p_risk,
                                },
                                "classes": f"edge-co risk-{p_risk}",
                            }
                        )
                    if pair_company_ids and not show_isolated:
                        for c in session.execute(
                            select(Company).where(Company.id.in_(sorted(pair_company_ids)))
                        ).scalars().all():
                            _ensure_company_node(
                                c.id, c.name, c.edrpou,
                                contact_phone=c.contact_phone, contact_email=c.contact_email,
                            )
                    else:
                        for c in session.execute(select(Company)).scalars().all():
                            _ensure_company_node(
                                c.id, c.name, c.edrpou,
                                contact_phone=c.contact_phone, contact_email=c.contact_email,
                            )

                    # Додаємо ребра SAME_CONTACT у PostgreSQL fallback
                    contact_rows = session.execute(
                        select(Company.id, Company.name, Company.edrpou, Company.contact_phone, Company.contact_email)
                        .where((Company.contact_phone.is_not(None)) | (Company.contact_email.is_not(None)))
                    ).all()
                    by_phone: Dict[str, List[tuple]] = defaultdict(list)
                    by_email: Dict[str, List[tuple]] = defaultdict(list)
                    for cid, cname, cedrpou, cphone, cemail in contact_rows:
                        if cphone:
                            by_phone[cphone].append((cid, cname, cedrpou))
                        if cemail:
                            by_email[cemail].append((cid, cname, cedrpou))
                    for ctype, ctype_ua, short_lbl, buckets in (
                        ("telephone", "телефон", "Телефон", by_phone),
                        ("email", "email", "Email", by_email),
                    ):
                        for cval, grp in buckets.items():
                            if len(grp) < 2:
                                continue
                            grp_sorted = sorted(grp, key=lambda x: x[0])
                            for i in range(len(grp_sorted)):
                                for j in range(i + 1, len(grp_sorted)):
                                    cid_a, name_a, edr_a = grp_sorted[i]
                                    cid_b, name_b, edr_b = grp_sorted[j]
                                    _ensure_company_node(cid_a, name_a, edr_a)
                                    _ensure_company_node(cid_b, name_b, edr_b)
                                    edges.append(
                                        {
                                            "data": {
                                                "source": f"company:{cid_a}",
                                                "target": f"company:{cid_b}",
                                                "label": f"Спільний {ctype_ua}: {cval}",
                                                "short_label": short_lbl,
                                                "edge_type": "SAME_CONTACT",
                                                "edge_width": 2.8,
                                                "risk_level": "high",
                                            },
                                            "classes": "edge-same-contact risk-high",
                                        }
                                    )
                finally:
                    session.close()

        # Враховуємо ступінь вузла (кількість зв'язків) для розміру кулі
        degree_cnt: Dict[str, int] = defaultdict(int)
        valid_edges: List[Dict[str, Any]] = []
        for e in edges:
            src_id, dst_id = e["data"]["source"], e["data"]["target"]
            if src_id in nodes_map and dst_id in nodes_map:
                valid_edges.append(e)
                degree_cnt[src_id] += 1
                degree_cnt[dst_id] += 1

        for nid, node in nodes_map.items():
            deg = degree_cnt.get(nid, 0)
            base_sz = int(node["data"].get("node_size", 14))
            node["data"]["node_size"] = min(26, max(base_sz, 13 + deg * 2))

        # Фільтрація до околиці обраної сутності
        if focus_entity_key:
            focus_ids = set()
            parsed = parse_entity_key(focus_entity_key)
            if parsed is not None:
                focus_ids.update(f"company:{cid}" for cid in parsed[1])
            keep_edges = [
                e for e in valid_edges if e["data"]["source"] in focus_ids or e["data"]["target"] in focus_ids
            ]
            neighbor_ids = set(focus_ids)
            for e in keep_edges:
                neighbor_ids.add(e["data"]["source"])
                neighbor_ids.add(e["data"]["target"])
            filtered_nodes = [n for nid, n in nodes_map.items() if nid in neighbor_ids]
            if filtered_nodes:
                return {
                    "backend": backend_used,
                    "elements": filtered_nodes + keep_edges,
                    "nodes_count": len(filtered_nodes),
                    "edges_count": len(keep_edges),
                    "isolated_hidden_count": 0,
                }

        # За замовчуванням приховуємо ізольовані вузли без зв'язків (щоб граф був охайним і читабельним)
        isolated_hidden = 0
        if not show_isolated and valid_edges:
            connected_ids = set(degree_cnt.keys())
            visible_nodes = [n for nid, n in nodes_map.items() if nid in connected_ids]
            isolated_hidden = len(nodes_map) - len(visible_nodes)
        else:
            visible_nodes = list(nodes_map.values())

        return {
            "backend": backend_used,
            "elements": visible_nodes + valid_edges,
            "nodes_count": len(visible_nodes),
            "edges_count": len(valid_edges),
            "isolated_hidden_count": isolated_hidden,
        }

    @staticmethod
    def _build_comparison_conclusion(report_dict: Dict[str, Any]) -> str:
        approaches = report_dict.get("approaches") or []
        if not approaches:
            return "Немає результатів для висновку."

        by_key = {a["sub_mode"]: a for a in approaches}
        mesa = by_key.get("adaptive_consensus")
        avg = by_key.get("averaging")
        vote = by_key.get("voting")
        svm = by_key.get("one_class_svm")

        if report_dict.get("has_ground_truth"):
            best = max(approaches, key=lambda x: (x.get("f1_score") or 0.0, -(x.get("false_positives") or 999)))
            parts = [
                f"Найкращий баланс точності й повноти: {best['approach_label']} "
                f"(F1={best['f1_score']}, Precision={best['precision']}, хибних спрацювань FP={best['false_positives']})."
            ]
            if mesa and avg and vote:
                parts.append(
                    f"Adaptive Mesa (F1={mesa['f1_score']}, FP={mesa['false_positives']}, переперевірок={mesa['reverification_count']}) "
                    f"проти статичних ансамблів: Averaging (F1={avg['f1_score']}, FP={avg['false_positives']}) та "
                    f"Voting (F1={vote['f1_score']}, FP={vote['false_positives']})."
                )
            if svm and (svm.get("false_positives") or 0) > 0:
                parts.append(
                    f"One-Class SVM дав найбільше хибних спрацювань (FP={svm['false_positives']}), що знижує якість статичного ансамблю."
                )
            return " ".join(parts)

        # Реальна БД без ground_truth
        parts = [
            "Без зовнішньої розмітки (ground_truth) точність F1/Precision не обчислюється — порівнюємо операційну поведінку."
        ]
        if mesa and avg and vote and svm:
            parts.append(
                f"One-Class SVM позначив {svm['anomalies_detected']} об'єктів, через що Static Averaging підняв "
                f"{avg['anomalies_detected']} тривог (перекіс через шум). "
                f"Adaptive Mesa виявила {mesa['anomalies_detected']} потенційних ризиків і виконала "
                f"{mesa['reverification_count']} консенсусних переперевірок для спірних сутностей."
            )
        return " ".join(parts)

    def get_entity_explainability_bundle(
        self,
        entity_row: Dict[str, Any],
        is_synthetic: bool = False,
    ) -> Dict[str, Any]:
        """Повертає предметний контекст закупівель Prozorro та зрозуміле текстове обґрунтування."""
        entity_type = str(entity_row.get("entity_type", "company"))
        if is_synthetic:
            procurement_ctx: Dict[str, Any] = {
                "is_synthetic": True,
                "entity_type": entity_type,
                "found": True,
                "synthetic_notice": (
                    "Це синтетичний профіль із демонстраційного стенда [SYNTHETIC BENCHMARK] — "
                    "реальні закупівлі Prozorro в базі даних для нього відсутні."
                ),
                "tenders": [],
                "shared_tenders": [],
                "partners": [],
                "affiliations": {},
                "features": {},
                "pair_features": {},
            }
        else:
            session = self.session_factory()
            try:
                if entity_type == "company" and entity_row.get("entity_id") is not None:
                    procurement_ctx = fetch_company_procurement_context(session, int(entity_row["entity_id"]))
                elif (
                    entity_type == "company_pair"
                    and entity_row.get("company_a_id") is not None
                    and entity_row.get("company_b_id") is not None
                ):
                    procurement_ctx = fetch_pair_procurement_context(
                        session,
                        int(entity_row["company_a_id"]),
                        int(entity_row["company_b_id"]),
                    )
                else:
                    procurement_ctx = {
                        "is_synthetic": False,
                        "entity_type": entity_type,
                        "found": False,
                        "tenders": [],
                        "shared_tenders": [],
                        "partners": [],
                        "affiliations": {},
                        "features": {},
                        "pair_features": {},
                    }
            except Exception as exc:
                logger.warning("Не вдалося завантажити контекст закупівель для %s: %s", entity_row.get("entity_key"), exc)
                procurement_ctx = {
                    "is_synthetic": False,
                    "entity_type": entity_type,
                    "found": False,
                    "error": str(exc),
                    "tenders": [],
                    "shared_tenders": [],
                    "partners": [],
                    "affiliations": {},
                    "features": {},
                    "pair_features": {},
                }
            finally:
                session.close()

        human_explanation = build_human_explanation(entity_row, procurement_ctx)
        return {
            "procurement_context": procurement_ctx,
            "human_explanation": human_explanation,
        }

    def run_comparison(self, source: str = "database", synthetic_seed: int = 42) -> Dict[str, Any]:
        """Запускає `ExperimentComparator` на реальній БД (без розмітки) або ізольованій синтетиці."""
        comparator = ExperimentComparator(
            detection_config=self.detection_config,
            agent_config=self.agent_config,
        )

        if source == "synthetic":
            bench = build_synthetic_benchmark(seed=synthetic_seed)
            report, runs = comparator.compare(
                test_companies=bench.test_companies,
                test_pairs=bench.test_pairs,
                test_ground_truth=bench.test_ground_truth,
                val_companies=bench.val_companies,
                val_pairs=bench.val_pairs,
                val_feedback=bench.val_ground_truth,
                train_companies=bench.train_companies,
                save_runs=False,
            )
            note = (
                "Контрольований [SYNTHETIC BENCHMARK] з ізольованими train/val/test вибірками (seed="
                f"{synthetic_seed}). Не є оцінкою ефективності на реальних торгах Prozorro."
            )
        else:
            loader = FeatureDataLoader(session_factory=self.session_factory)
            db_companies, db_pairs = loader.load_all()
            report, runs = comparator.compare(
                test_companies=db_companies,
                test_pairs=db_pairs,
                test_ground_truth=None,
                save_runs=False,
            )
            note = "Реальний датасет PostgreSQL без зовнішньої розмітки ground_truth."

        report_dict = report.model_dump(mode="json")
        result_payload = {
            "source": source,
            "is_synthetic": source == "synthetic",
            "note": note,
            "summary_conclusion": self._build_comparison_conclusion(report_dict),
            "report": report_dict,
            "runs_statuses": {r.sub_mode: r.status for r in runs},
        }
        result_payload["mesa_justification"] = build_mesa_justification(result_payload)
        return result_payload
