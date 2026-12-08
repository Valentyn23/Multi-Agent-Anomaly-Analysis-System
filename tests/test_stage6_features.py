"""Тести Етапу 6: поведінкові, конкурентні, графові ознаки та FeaturePipeline."""

from datetime import datetime, timezone
from decimal import Decimal
import unittest

from sqlalchemy import func, select

from src.database.models import (
    Bid,
    Company,
    CompanyFeatures,
    CompanyPairFeatures,
    Lot,
    ProcuringEntity,
    Tender,
)
from src.database.neo4j import get_neo4j_session
from src.database.postgres import get_session_factory
from src.features import (
    FeaturePipeline,
    compute_behavioral_features,
    compute_competitive_features,
    compute_graph_features,
    load_contest_participation,
)


class TestStage6Features(unittest.TestCase):
    """Перевірка розрахунку 12+ ознак у PostgreSQL, Neo4j GDS та їх збереження."""

    TEST_EDRPOUS = ("66000001", "66000002", "66000003")
    TEST_PE_EDRPOU = "66009999"
    TEST_TENDER_IDS = ("UA-TEST-F6-001", "UA-TEST-F6-002", "UA-TEST-F6-003")

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()

    def _cleanup(self):
        with self.session_factory() as s:
            for tid in self.TEST_TENDER_IDS:
                t = s.execute(select(Tender).where(Tender.prozorro_id == tid)).scalars().first()
                if t:
                    s.delete(t)
            s.flush()
            for ed in self.TEST_EDRPOUS:
                c = s.execute(select(Company).where(Company.edrpou == ed)).scalars().first()
                if c:
                    s.delete(c)
            pe = s.execute(select(ProcuringEntity).where(ProcuringEntity.edrpou == self.TEST_PE_EDRPOU)).scalars().first()
            if pe:
                s.delete(pe)
            s.commit()

        with get_neo4j_session() as ns:
            ns.run(
                """
                MATCH (t:Tender) WHERE t.prozorro_id IN $tids
                OPTIONAL MATCH (l:Lot)-[:PART_OF]->(t)
                DETACH DELETE l, t
                """,
                tids=list(self.TEST_TENDER_IDS),
            )
            ns.run("MATCH (pe:ProcuringEntity {edrpou: $ed}) DETACH DELETE pe", ed=self.TEST_PE_EDRPOU)
            ns.run("MATCH (c:Company) WHERE c.edrpou IN $eds DETACH DELETE c", eds=list(self.TEST_EDRPOUS))

    def setUp(self):
        self._cleanup()

    def tearDown(self):
        self._cleanup()
        # Повертаємо консистентний стан таблиць ознак для поточного датасету
        FeaturePipeline(session_factory=self.session_factory).run(sync_to_neo4j=False)

    def _seed_triangle_scenario(self):
        """Створює сценарій зі спільними торгами, багатолотовим тендером і спільним сусідом:
        - Tender 1 (без лотів): C1 (100, winner) + C2 (105)
        - Tender 2 (2 лоти):
            Lot 1: C1 (200) + C3 (190, winner)
            Lot 2: C2 (300, winner) + C3 (330)
        Отже C1 і C2 мають спільного сусіда C3 (common_neighbors=1 для C1-C2),
        а C1 бере участь у двох окремих конкурсах (T1 і T2.Lot1).
        """
        now = datetime.now(timezone.utc)
        with self.session_factory() as s:
            pe = ProcuringEntity(edrpou=self.TEST_PE_EDRPOU, name="[F6] Замовник")
            c1 = Company(edrpou="66000001", name="[F6] Компанія 1")
            c2 = Company(edrpou="66000002", name="[F6] Компанія 2")
            c3 = Company(edrpou="66000003", name="[F6] Компанія 3")
            s.add_all([pe, c1, c2, c3])
            s.flush()

            t1 = Tender(
                prozorro_id="UA-TEST-F6-001",
                title="[F6] Тендер 1",
                status="complete",
                expected_value=Decimal("120.00"),
                date_created=now,
                procuring_entity_id=pe.id,
            )
            t2 = Tender(
                prozorro_id="UA-TEST-F6-002",
                title="[F6] Багатолотовий тендер 2",
                status="complete",
                expected_value=Decimal("550.00"),
                date_created=now,
                procuring_entity_id=pe.id,
            )
            t3 = Tender(
                prozorro_id="UA-TEST-F6-003",
                title="[F6] Повторний тендер 3",
                status="complete",
                expected_value=Decimal("120.00"),
                date_created=now,
                procuring_entity_id=pe.id,
            )
            s.add_all([t1, t2, t3])
            s.flush()

            lot1 = Lot(tender_id=t2.id, prozorro_id="f6_lot_1", title="Lot 1", expected_value=Decimal("220.00"))
            lot2 = Lot(tender_id=t2.id, prozorro_id="f6_lot_2", title="Lot 2", expected_value=Decimal("330.00"))
            s.add_all([lot1, lot2])
            s.flush()

            bids = [
                # T1: C1 vs C2
                Bid(prozorro_id="f6_b1", tender_id=t1.id, company_id=c1.id, amount=Decimal("100.00"), status="active", is_winner=True, submitted_at=now),
                Bid(prozorro_id="f6_b2", tender_id=t1.id, company_id=c2.id, amount=Decimal("105.00"), status="active", is_winner=False, submitted_at=now),
                # T3: C1 vs C2 (повторний контакт -> repeat_co_participation_rate > 0)
                Bid(prozorro_id="f6_b3", tender_id=t3.id, company_id=c1.id, amount=Decimal("110.00"), status="active", is_winner=False, submitted_at=now),
                Bid(prozorro_id="f6_b4", tender_id=t3.id, company_id=c2.id, amount=Decimal("100.00"), status="active", is_winner=True, submitted_at=now),
                # T2 Lot 1: C1 vs C3
                Bid(prozorro_id="f6_b5:f6_lot_1", tender_id=t2.id, lot_id=lot1.id, company_id=c1.id, amount=Decimal("200.00"), status="active", is_winner=False, submitted_at=now),
                Bid(prozorro_id="f6_b6:f6_lot_1", tender_id=t2.id, lot_id=lot1.id, company_id=c3.id, amount=Decimal("190.00"), status="active", is_winner=True, submitted_at=now),
                # T2 Lot 2: C2 vs C3
                Bid(prozorro_id="f6_b7:f6_lot_2", tender_id=t2.id, lot_id=lot2.id, company_id=c2.id, amount=Decimal("300.00"), status="active", is_winner=True, submitted_at=now),
                Bid(prozorro_id="f6_b8:f6_lot_2", tender_id=t2.id, lot_id=lot2.id, company_id=c3.id, amount=Decimal("330.00"), status="active", is_winner=False, submitted_at=now),
            ]
            s.add_all(bids)
            s.commit()
            return c1.id, c2.id, c3.id

    def test_behavioral_and_competitive_features(self):
        c1_id, c2_id, c3_id = self._seed_triangle_scenario()

        with self.session_factory() as s:
            idx = load_contest_participation(s, company_ids=[c1_id, c2_id, c3_id])
            behav = compute_behavioral_features(s, participation_index=idx)
            comp = compute_competitive_features(s, participation_index=idx)

        # C1: 3 конкурси (T1, T3, T2.Lot1), 1 перемога, завжди 1 конкурент, 2/3 з повторюваним C2
        self.assertEqual(behav[c1_id]["total_participations"], 3)
        self.assertEqual(behav[c1_id]["total_wins"], 1)
        self.assertAlmostEqual(behav[c1_id]["win_rate"], 1 / 3, places=4)
        self.assertAlmostEqual(behav[c1_id]["avg_competitors"], 1.0, places=4)
        self.assertAlmostEqual(behav[c1_id]["repeat_co_participation_rate"], 2 / 3, places=4)

        # C3: 2 лоти (T2.Lot1, T2.Lot2), 1 перемога, обидва рази різні партнери -> repeat=0.0
        self.assertEqual(behav[c3_id]["total_participations"], 2)
        self.assertEqual(behav[c3_id]["total_wins"], 1)
        self.assertAlmostEqual(behav[c3_id]["repeat_co_participation_rate"], 0.0, places=4)

        # Пара (C1, C2): 2 спільні участі з 4 в об'єднанні -> Jaccard 0.5, 50/50 перемог
        pair_key = tuple(sorted((c1_id, c2_id)))
        self.assertIn(pair_key, comp)
        self.assertEqual(comp[pair_key]["co_participation_count"], 2)
        self.assertAlmostEqual(comp[pair_key]["co_participation_rate"], 0.5, places=4)
        self.assertAlmostEqual(comp[pair_key]["avg_shared_participants"], 2.0, places=4)
        self.assertAlmostEqual(comp[pair_key]["win_share_a_in_shared"], 0.5, places=4)
        self.assertAlmostEqual(comp[pair_key]["win_share_b_in_shared"], 0.5, places=4)
        self.assertGreater(comp[pair_key]["avg_bid_price_diff_pct"], 0.0)

    def test_pipeline_persistence_neo4j_gds_and_idempotency(self):
        c1_id, c2_id, c3_id = self._seed_triangle_scenario()
        pipeline = FeaturePipeline(session_factory=self.session_factory)

        res1 = pipeline.run(sync_to_neo4j=True)
        self.assertEqual(res1["status"], "completed")
        self.assertGreaterEqual(res1["companies_processed"], 3)
        self.assertGreaterEqual(res1["pairs_processed"], 3)

        # Перевірка що тимчасова GDS-проекція була прибрана
        with get_neo4j_session() as ns:
            g_list = ns.run("CALL gds.graph.list() YIELD graphName RETURN graphName").data()
            self.assertEqual(g_list, [])

            # Повторна перевірка compute_graph_features для трикутника
            g_res = compute_graph_features(ns)
            self.assertEqual(g_res.company_metrics["66000001"]["co_bidding_neighbors_count"], 2)
            self.assertGreater(g_res.company_metrics["66000001"]["degree_centrality"], 0.0)
            self.assertGreater(g_res.company_metrics["66000001"]["pagerank"], 0.0)
            self.assertEqual(g_res.pair_common_neighbors[("66000001", "66000002")], 1)

        with self.session_factory() as s:
            cf_count_1 = s.execute(select(func.count()).select_from(CompanyFeatures)).scalar()
            pf_count_1 = s.execute(select(func.count()).select_from(CompanyPairFeatures)).scalar()

            pair_row = s.execute(
                select(CompanyPairFeatures).where(
                    CompanyPairFeatures.company_a_id == min(c1_id, c2_id),
                    CompanyPairFeatures.company_b_id == max(c1_id, c2_id),
                )
            ).scalars().first()
            self.assertIsNotNone(pair_row)
            self.assertEqual(pair_row.common_neighbors_count, 1)

        # Повторний запуск конвеєра повинен бути ідемпотентним (жодних дублікатів)
        pipeline.run(sync_to_neo4j=True)
        with self.session_factory() as s:
            cf_count_2 = s.execute(select(func.count()).select_from(CompanyFeatures)).scalar()
            pf_count_2 = s.execute(select(func.count()).select_from(CompanyPairFeatures)).scalar()
            self.assertEqual(cf_count_1, cf_count_2)
            self.assertEqual(pf_count_1, pf_count_2)
