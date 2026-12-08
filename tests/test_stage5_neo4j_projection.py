"""Тести оновленої схеми Neo4j та ідемпотентної багатолотової проекції (Етап 5.6)."""

import json
import unittest
from pathlib import Path

from src.collectors.collector import ProzorroCollector
from src.collectors.mapper import EntityMapper
from src.collectors.parser import TenderParser
from src.database.neo4j import get_neo4j_session
from src.database.neo4j_schema import setup_neo4j_schema, verify_neo4j_schema
from src.database.postgres import get_session_factory
from tests.test_collector_persistence import cleanup_fixture_records

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestNeo4jMultiLotProjection(unittest.TestCase):
    """Перевірка проекції багатолотових закупівель у Neo4j та її ідемпотентності."""

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()
        setup_neo4j_schema()

    def _cleanup(self):
        with self.session_factory() as s:
            cleanup_fixture_records(s)
        with get_neo4j_session() as ns:
            ns.run(
                """
                MATCH (t:Tender {prozorro_id: 'UA-2026-11-18-900002-b'})
                OPTIONAL MATCH (l:Lot)-[:PART_OF]->(t)
                DETACH DELETE l, t
                """
            )
            ns.run("MATCH (pe:ProcuringEntity {edrpou: '77002233'}) DETACH DELETE pe")
            ns.run("MATCH (c:Company) WHERE c.edrpou IN ['77220001', '77220002'] DETACH DELETE c")

    def setUp(self):
        self._cleanup()

    def tearDown(self):
        self._cleanup()

    def test_neo4j_lot_schema_exists(self):
        schema = verify_neo4j_schema()
        self.assertIn("lot_prozorro_id_unique", schema["constraints"])
        self.assertTrue(any("lot_status_idx" in i for i in schema["indexes"]))

    def test_multi_lot_projection_and_idempotency(self):
        with open(FIXTURES_DIR / "tender_multi_lot.json", encoding="utf-8") as fh:
            payload = json.load(fh)
        parsed = TenderParser.parse_tender_payload(payload)

        with self.session_factory() as session:
            EntityMapper.save_parsed_tender(session, parsed)
            session.commit()

        collector = ProzorroCollector(session_factory=self.session_factory)
        stats1 = collector.sync_to_graph()
        self.assertGreaterEqual(stats1["lots"], 2)

        # Повторна синхронізація має бути повністю ідемпотентною
        collector.sync_to_graph()

        with get_neo4j_session() as ns:
            rec = ns.run(
                """
                MATCH (t:Tender {prozorro_id: 'UA-2026-11-18-900002-b'})
                RETURN
                    count { MATCH (l:Lot)-[:PART_OF]->(t) } AS lots_cnt,
                    count { MATCH (:Company)-[r:BID_ON_LOT]->(:Lot)-[:PART_OF]->(t) } AS bid_lot_cnt,
                    count { MATCH (:Company)-[w:WON_LOT]->(:Lot)-[:PART_OF]->(t) } AS won_lot_cnt,
                    count { MATCH (:Company)-[p:PARTICIPATED_IN]->(t) } AS part_cnt
                """
            ).single()
            self.assertEqual(rec["lots_cnt"], 2)
            self.assertEqual(rec["bid_lot_cnt"], 4)
            self.assertEqual(rec["won_lot_cnt"], 2)
            self.assertEqual(rec["part_cnt"], 4)

    def test_same_contact_projection_in_neo4j(self):
        with open(FIXTURES_DIR / "tender_multi_lot.json", encoding="utf-8") as fh:
            payload = json.load(fh)
        for bid in payload["data"]["bids"]:
            bid["tenderers"][0]["contactPoint"] = {
                "telephone": "+38 (044) 777-88-99",
                "email": "shared@collusion.test",
            }
        parsed = TenderParser.parse_tender_payload(payload)

        with self.session_factory() as session:
            EntityMapper.save_parsed_tender(session, parsed)
            session.commit()

        collector = ProzorroCollector(session_factory=self.session_factory)
        stats = collector.sync_to_graph()
        self.assertGreaterEqual(stats["same_contacts"], 2)

        with get_neo4j_session() as ns:
            cnt = ns.run(
                """
                MATCH (c1:Company)-[r:SAME_CONTACT]->(c2:Company)
                WHERE c1.edrpou IN ['77220001', '77220002']
                  AND c2.edrpou IN ['77220001', '77220002']
                RETURN count(r) AS rels
                """
            ).single()["rels"]
            self.assertEqual(cnt, 2)
