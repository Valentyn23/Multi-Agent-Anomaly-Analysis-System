"""Живі інтеграційні тести контрольного збору реальних даних Prozorro API v2.5."""

import unittest
import pytest

from sqlalchemy import func, select

from src.collectors.collector import ProzorroCollector
from src.collectors.prozorro_client import ProzorroClient
from src.collectors.rate_limiter import RateLimiter
from src.collectors.retry import RetryPolicy
from src.database.models import Bid, CollectorCheckpoint, Contract, Lot, Tender
from src.database.neo4j import get_neo4j_session
from src.database.postgres import get_session_factory


@pytest.mark.live
class TestLiveProzorroCollector(unittest.TestCase):
    """Контрольований збір невеликої вибірки реальних закупівель Prozorro API."""

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()
        cls.client = ProzorroClient(
            rate_limiter=RateLimiter(requests_per_second=2.0, burst_capacity=3),
            retry_policy=RetryPolicy(max_retries=3, initial_backoff=1.0),
        )
        cls.collector = ProzorroCollector(
            client=cls.client,
            session_factory=cls.session_factory,
            checkpoint_name="prozorro_live_control_sample",
            auto_sync_neo4j=False,
        )

    def test_01_controlled_live_batch_and_checkpoint(self):
        """Завантажує контрольну пачку (5 останніх закупівель), зберігає в PG та проектує в Neo4j."""
        res = self.collector.collect_batch(limit=5, forward=False, project_to_neo4j=True)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["items_count"], 5)
        self.assertGreaterEqual(res["total_processed"], 1)
        self.assertIsNotNone(res["next_offset"])

        with self.session_factory() as session:
            cp = session.execute(
                select(CollectorCheckpoint).where(
                    CollectorCheckpoint.collector_name == "prozorro_live_control_sample"
                )
            ).scalars().first()
            self.assertIsNotNone(cp)
            self.assertEqual(cp.offset_token, res["next_offset"])
            self.assertGreaterEqual(cp.total_collected, res["total_processed"])

    def test_02_live_lot_tender_and_idempotency_rerun(self):
        """Завантажує реальну лотну закупівлю та перевіряє ідемпотентність повторного імпорту."""
        target_uuid = "b582261d670c4bc0826fbdeb828f7b95"  # UA-2026-11-18-003655-a
        stats1 = self.collector.collect_tender_by_id(target_uuid, project_to_neo4j=True)
        self.assertGreaterEqual(stats1["lots_count"], 1)

        with self.session_factory() as session:
            t = session.execute(
                select(Tender).where(Tender.prozorro_uuid == target_uuid)
            ).scalars().first()
            self.assertIsNotNone(t)
            self.assertIsNotNone(t.raw_data)
            lots_before = session.execute(
                select(func.count()).select_from(Lot).where(Lot.tender_id == t.id)
            ).scalar()
            bids_before = session.execute(
                select(func.count()).select_from(Bid).where(Bid.tender_id == t.id)
            ).scalar()
            contracts_before = session.execute(
                select(func.count()).select_from(Contract).where(Contract.tender_id == t.id)
            ).scalar()
            prozorro_id = t.prozorro_id

        # Повторний запуск по тій самій закупівлі не повинен дублювати записи в PG та Neo4j
        stats2 = self.collector.collect_tender_by_id(target_uuid, project_to_neo4j=True)
        self.assertTrue(stats2["is_update"])

        with self.session_factory() as session:
            t2 = session.execute(
                select(Tender).where(Tender.prozorro_uuid == target_uuid)
            ).scalars().first()
            lots_after = session.execute(
                select(func.count()).select_from(Lot).where(Lot.tender_id == t2.id)
            ).scalar()
            bids_after = session.execute(
                select(func.count()).select_from(Bid).where(Bid.tender_id == t2.id)
            ).scalar()
            contracts_after = session.execute(
                select(func.count()).select_from(Contract).where(Contract.tender_id == t2.id)
            ).scalar()

        self.assertEqual(lots_before, lots_after)
        self.assertEqual(bids_before, bids_after)
        self.assertEqual(contracts_before, contracts_after)

        with get_neo4j_session() as ns:
            rec = ns.run(
                """
                MATCH (t:Tender {prozorro_id: $pid})
                RETURN count { MATCH (l:Lot)-[:PART_OF]->(t) } AS lots_cnt,
                       count { MATCH (:Company)-[p:PARTICIPATED_IN]->(t) } AS bids_cnt,
                       count { MATCH (:Company)-[w:WON]->(t) } AS won_cnt
                """,
                pid=prozorro_id,
            ).single()
            self.assertEqual(rec["lots_cnt"], lots_after)
            self.assertEqual(rec["bids_cnt"], bids_after)
            self.assertEqual(rec["won_cnt"], contracts_after)
