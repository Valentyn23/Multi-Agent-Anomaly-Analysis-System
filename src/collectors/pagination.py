"""Керування курсорною пагінацією по стрічці змін Prozorro API."""

import logging
from typing import Any, Dict, Generator, List, Optional, Set

from src.collectors.prozorro_client import ProzorroClient

logger = logging.getLogger(__name__)


class PaginationManager:
    """Менеджер курсорної пагінації OpenProcurement / Prozorro API.

    Підтримує:
    - послідовне проходження стрічки за `next_page.offset`;
    - обмеження на максимальну кількість сторінок (`max_pages`) або елементів (`max_items`);
    - виявлення досягнення кінця актуальної стрічки (`data == []`);
    - захист від зациклення при повторенні `offset`.
    """

    def __init__(
        self,
        client: ProzorroClient,
        batch_size: int = 100,
        descending: bool = False,
        opt_fields: Optional[List[str]] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size має бути більшим за 0")
        self.client = client
        self.batch_size = min(batch_size, 1000)
        self.descending = descending
        self.opt_fields = opt_fields

    def iter_feed(
        self,
        start_offset: Optional[str] = None,
        max_pages: Optional[int] = None,
        max_items: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, Optional[str]]:
        """Генерує сторінки стрічки змін Prozorro з поверненням фінального offset."""
        current_offset: Optional[str] = start_offset
        pages_processed = 0
        items_yielded = 0
        seen_offsets: Set[str] = set()

        while True:
            if max_pages is not None and pages_processed >= max_pages:
                logger.info("Пагінація зупинена: досягнуто max_pages=%d", max_pages)
                break

            if current_offset:
                if current_offset in seen_offsets:
                    logger.warning("Виявлено повторний offset '%s'. Захист від циклу.", current_offset)
                    break
                seen_offsets.add(current_offset)

            page_limit = self.batch_size
            if max_items is not None:
                remaining = max_items - items_yielded
                if remaining <= 0:
                    break
                page_limit = min(page_limit, remaining)

            page = self.client.get_tenders_page(
                offset=current_offset,
                limit=page_limit,
                descending=self.descending,
                opt_fields=self.opt_fields,
            )

            data: List[Dict[str, Any]] = page.get("data") or []
            next_offset_raw = (page.get("next_page") or {}).get("offset")
            next_offset = str(next_offset_raw) if next_offset_raw else None
            pages_processed += 1

            if not data:
                logger.info("Стрічку Prozorro вичерпано (порожній масив data).")
                if next_offset:
                    current_offset = next_offset
                break

            yield page
            items_yielded += len(data)

            if max_items is not None and items_yielded >= max_items:
                logger.info("Досягнуто ліміту елементів max_items=%d", max_items)
                if next_offset:
                    current_offset = next_offset
                break

            if not next_offset or next_offset == current_offset or next_offset in seen_offsets:
                logger.info("Пагінацію завершено: next_offset='%s' не просуває курсор.", next_offset)
                break

            current_offset = next_offset

        return current_offset
