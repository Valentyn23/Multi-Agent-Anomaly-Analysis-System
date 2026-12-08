"""Unit-тести для PaginationManager."""

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.collectors.collector import ProzorroCollector
from src.collectors.pagination import PaginationManager


class TestPaginationManager(unittest.TestCase):
    """Тести менеджера курсорної пагінації OpenProcurement Feed."""

    def _make_client(self, pages: list) -> MagicMock:
        client = MagicMock()
        client.get_tenders_page.side_effect = pages
        return client

    def test_iter_feed_until_empty_data(self):
        client = self._make_client([
            {"data": [{"id": "t1"}, {"id": "t2"}], "next_page": {"offset": "off_2"}},
            {"data": [], "next_page": {"offset": "off_2"}},
        ])
        mgr = PaginationManager(client=client, batch_size=10)
        collected = list(mgr.iter_feed(start_offset="off_1"))
        self.assertEqual(len(collected), 1)
        self.assertEqual([x["id"] for x in collected[0]["data"]], ["t1", "t2"])

    def test_iter_feed_respects_max_pages(self):
        pages = [
            {"data": [{"id": f"t{i}"}], "next_page": {"offset": f"off_{i+1}"}}
            for i in range(5)
        ]
        client = self._make_client(pages)
        mgr = PaginationManager(client=client, batch_size=1)
        collected = list(mgr.iter_feed(max_pages=3))
        self.assertEqual(len(collected), 3)
        self.assertEqual(client.get_tenders_page.call_count, 3)

    def test_iter_feed_respects_max_items(self):
        pages = [
            {"data": [{"id": "a"}, {"id": "b"}], "next_page": {"offset": "off_2"}},
            {"data": [{"id": "c"}, {"id": "d"}], "next_page": {"offset": "off_3"}},
        ]
        client = self._make_client(pages)
        mgr = PaginationManager(client=client, batch_size=2)
        collected = list(mgr.iter_feed(max_items=3))
        self.assertEqual(len(collected), 2)
        # Другий запит мав отримати limit=1, щоб не перевищити max_items=3
        second_call_kwargs = client.get_tenders_page.call_args_list[1].kwargs
        self.assertEqual(second_call_kwargs["limit"], 1)

    def test_iter_feed_stops_on_repeated_offset_cycle(self):
        client = self._make_client([
            {"data": [{"id": "t1"}], "next_page": {"offset": "same_off"}},
            {"data": [{"id": "t2"}], "next_page": {"offset": "same_off"}},
        ])
        mgr = PaginationManager(client=client, batch_size=10)
        collected = list(mgr.iter_feed(start_offset="same_off", max_pages=5))
        # Після першої сторінки next_offset == current_offset ('same_off') -> зупинка
        self.assertEqual(len(collected), 1)
        self.assertEqual(client.get_tenders_page.call_count, 1)

    def test_iter_feed_passes_descending_and_opt_fields(self):
        client = self._make_client([{"data": [], "next_page": {}}])
        mgr = PaginationManager(client=client, batch_size=5, descending=True, opt_fields=["status"])
        list(mgr.iter_feed(start_offset="123.0"))
        client.get_tenders_page.assert_called_once_with(
            offset="123.0", limit=5, descending=True, opt_fields=["status"]
        )


class TestProzorroCollectorCompetitiveFilter(unittest.TestCase):
    """Регресійні unit-тести фільтрації конкурентних торгів у ProzorroCollector."""

    def test_only_competitive_completed_uses_parsed_bids_dict_key(self):
        fixtures_dir = Path(__file__).parent / "fixtures"
        with open(fixtures_dir / "tender_single_lot.json", encoding="utf-8") as fh:
            competitive_payload = json.load(fh)

        empty_bids_payload = copy.deepcopy(competitive_payload)
        empty_bids_payload["data"]["id"] = "empty-bids-uuid"
        empty_bids_payload["data"]["tenderID"] = "UA-2026-11-18-999999-a"
        empty_bids_payload["data"]["bids"] = []

        feed_page = {
            "data": [
                {"id": "skip-limited", "status": "complete", "procurementMethod": "limited"},
                {"id": "skip-active", "status": "active.tendering", "procurementMethod": "open"},
                {"id": "empty-bids-uuid", "status": "complete", "procurementMethod": "open"},
                {
                    "id": competitive_payload["data"]["id"],
                    "status": "complete",
                    "procurementMethod": "open",
                    "dateModified": competitive_payload["data"]["dateModified"],
                },
            ],
            "next_page": {"offset": "next-off-1"},
        }

        client = MagicMock()
        client.get_tender_details.side_effect = [empty_bids_payload, competitive_payload]

        session = MagicMock()
        collector = ProzorroCollector(client=client, session_factory=MagicMock(return_value=session))
        collector.checkpoint_manager = MagicMock()

        with patch("src.collectors.collector.EntityMapper.save_parsed_tender") as mock_save:
            mock_save.return_value = {
                "is_update": False,
                "prozorro_id": competitive_payload["data"]["tenderID"],
                "lots_count": 1,
                "bids_count": 2,
                "contracts_count": 1,
            }
            res = collector._process_feed_page(
                session=session,
                feed_page=feed_page,
                only_competitive_completed=True,
                max_to_save=5,
            )

        self.assertEqual(res["saved_new"], 1)
        self.assertEqual(res["updated_existing"], 0)
        self.assertEqual(res["skipped_non_competitive"], 3)
        self.assertEqual(res["bids_saved"], 2)
        self.assertEqual(client.get_tender_details.call_count, 2)
        mock_save.assert_called_once()
        saved_parsed = mock_save.call_args.args[1]
        self.assertIsInstance(saved_parsed, dict)
        self.assertTrue(saved_parsed.get("bids"))

    def test_cpv_and_edrpou_filtering_in_process_feed_page(self):
        fixtures_dir = Path(__file__).parent / "fixtures"
        with open(fixtures_dir / "tender_single_lot.json", encoding="utf-8") as fh:
            payload_match = json.load(fh)

        # payload_match має cpv_code = "30197630-1" і procuringEntity.identifier.id = "77001122"
        payload_other_cpv = copy.deepcopy(payload_match)
        payload_other_cpv["data"]["id"] = "other-cpv-uuid"
        payload_other_cpv["data"]["tenderID"] = "UA-2026-11-18-900099-a"
        payload_other_cpv["data"]["items"][0]["classification"]["id"] = "45210000-2"

        feed_page = {
            "data": [
                {
                    "id": "wrong-edrpou-feed-skip",
                    "status": "complete",
                    "procurementMethod": "open",
                    "procuringEntity": {"identifier": {"id": "99999999"}},
                },
                {
                    "id": "other-cpv-uuid",
                    "status": "complete",
                    "procurementMethod": "open",
                },
                {
                    "id": payload_match["data"]["id"],
                    "status": "complete",
                    "procurementMethod": "open",
                },
            ],
            "next_page": {"offset": "next-off-2"},
        }

        client = MagicMock()
        client.get_tender_details.side_effect = [payload_other_cpv, payload_match]
        session = MagicMock()
        collector = ProzorroCollector(client=client, session_factory=MagicMock(return_value=session))
        collector.checkpoint_manager = MagicMock()

        with patch("src.collectors.collector.EntityMapper.save_parsed_tender") as mock_save:
            mock_save.return_value = {
                "is_update": False,
                "prozorro_id": payload_match["data"]["tenderID"],
                "lots_count": 1,
                "bids_count": 2,
                "contracts_count": 1,
            }
            res = collector._process_feed_page(
                session=session,
                feed_page=feed_page,
                only_competitive_completed=True,
                cpv_prefixes=["3019"],
                procuring_entity_edrpous=["77001122"],
            )

        self.assertEqual(res["saved_new"], 1)
        self.assertEqual(res["skipped_by_filter"], 2)
        self.assertEqual(client.get_tender_details.call_count, 2)
        mock_save.assert_called_once()

    def test_collect_targeted_tenders_runs_pipeline_and_neo4j(self):
        session = MagicMock()
        collector = ProzorroCollector(client=MagicMock(), session_factory=MagicMock(return_value=session))
        collector.checkpoint_manager = MagicMock()

        with (
            patch.object(
                collector,
                "collect_stream",
                return_value={
                    "status": "completed",
                    "pages_processed": 3,
                    "total_tenders_saved_new": 10,
                    "total_tenders_updated": 0,
                    "total_tenders_skipped": 5,
                    "total_tenders_skipped_by_filter": 20,
                    "total_tenders_processed": 10,
                    "total_lots": 10,
                    "total_bids": 25,
                    "total_contracts": 10,
                    "duration_seconds": 1.2,
                    "graph_stats": None,
                },
            ) as mock_stream,
            patch("src.collectors.collector.FeaturePipeline") as mock_fp_cls,
        ):
            mock_fp_cls.return_value.run.return_value = {
                "status": "completed",
                "companies_processed": 18,
                "pairs_processed": 7,
                "duration_seconds": 0.3,
            }
            out = collector.collect_targeted_tenders(
                max_tenders=10,
                cpv_prefixes=["45"],
                reset_checkpoint=True,
                recompute_features=True,
                project_to_neo4j=True,
            )

        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["cpv_prefixes"], ["45"])
        self.assertEqual(out["collected"]["total_tenders_saved_new"], 10)
        self.assertEqual(out["features"]["pairs_processed"], 7)
        mock_stream.assert_called_once()
        mock_fp_cls.return_value.run.assert_called_once_with(sync_to_neo4j=True)

