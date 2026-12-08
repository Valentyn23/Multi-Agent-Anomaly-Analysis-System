"""Unit-тести для PaginationManager."""

import unittest
from unittest.mock import MagicMock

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
