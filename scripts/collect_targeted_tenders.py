"""CLI-скрипт для цільового пакетного збору конкурентних торгів Prozorro."""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collectors.collector import ProzorroCollector  # noqa: E402
from src.database import close_all_database_connections  # noqa: E402


def _default_checkpoint_name(cpv: Optional[List[str]], edrpou: Optional[List[str]]) -> str:
    parts: List[str] = ["prozorro_targeted"]
    if cpv:
        parts.append("cpv_" + "_".join(c.strip() for c in cpv if c.strip()))
    if edrpou:
        parts.append("edrpou_" + "_".join(e.strip() for e in edrpou if e.strip()))
    if len(parts) == 1:
        return "prozorro_targeted_competitive"
    return "_".join(parts)[:64]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Цільовий пакетний збір завершених конкурентних торгів Prozorro (open/selective зі ставками)"
    )
    parser.add_argument("--max-tenders", type=int, default=300, help="Цільова кількість збережених тендерів (за замовчуванням 300)")
    parser.add_argument("--max-pages", type=int, default=200, help="Максимум сторінок стрічки Prozorro для перегляду (за замовчуванням 200)")
    parser.add_argument("--page-size", type=int, default=100, help="Розмір сторінки стрічки Prozorro (до 1000, за замовчуванням 100)")
    parser.add_argument("--cpv", nargs="+", default=None, help="Фільтр за префіксами CPV-коду, напр. --cpv 45 09")
    parser.add_argument("--edrpou", nargs="+", default=None, help="Фільтр за ЄДРПОУ замовника, напр. --edrpou 01234567")
    parser.add_argument("--checkpoint-name", default=None, help="Назва контрольної точки в PostgreSQL")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Скинути offset контрольної точки та почати з краю стрічки")
    parser.add_argument("--offset", default=None, help="Явний початковий offset курсора Prozorro")
    parser.add_argument("--forward", action="store_true", help="Читати стрічку вперед (за замовчуванням descending=True — від найсвіжіших)")
    parser.add_argument("--no-features", action="store_true", help="Не запускати FeaturePipeline після збору")
    parser.add_argument("--no-neo4j", action="store_true", help="Не оновлювати проекцію Neo4j після збору")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    checkpoint_name = args.checkpoint_name or _default_checkpoint_name(args.cpv, args.edrpou)

    collector = ProzorroCollector(checkpoint_name=checkpoint_name)
    try:
        result = collector.collect_targeted_tenders(
            max_tenders=args.max_tenders,
            max_pages=args.max_pages,
            page_size=args.page_size,
            cpv_prefixes=args.cpv,
            procuring_entity_edrpous=args.edrpou,
            forward=args.forward,
            offset=args.offset,
            reset_checkpoint=args.reset_checkpoint,
            only_competitive_completed=True,
            recompute_features=not args.no_features,
            project_to_neo4j=not args.no_neo4j,
        )
        coll = result["collected"]
        feat = result.get("features") or {}
        print("=" * 70)
        print("Цільовий збір Prozorro завершено")
        print(f"  Checkpoint      : {result['checkpoint_name']}")
        print(f"  CPV префікси    : {result['cpv_prefixes'] or 'усі'}")
        print(f"  ЄДРПОУ замовн.  : {result['procuring_entity_edrpous'] or 'усі'}")
        print(f"  Сторінок опрац. : {coll['pages_processed']}")
        print(f"  Збережено нових : {coll['total_tenders_saved_new']}")
        print(f"  Оновлено існ.   : {coll['total_tenders_updated']}")
        print(f"  Пропущено (неконк./незав.): {coll['total_tenders_skipped']}")
        print(f"  Пропущено (фільтр CPV/ЄДРПОУ): {coll.get('total_tenders_skipped_by_filter', 0)}")
        print(f"  Ставок/Договорів: {coll['total_bids']} / {coll['total_contracts']}")
        print(f"  Тривалість збору: {coll['duration_seconds']} с")
        if feat:
            print(
                f"  FeaturePipeline : компаній={feat.get('companies_processed', 0)}, "
                f"пар={feat.get('pairs_processed', 0)}, час={feat.get('duration_seconds', 0)} с"
            )
        print("=" * 70)
        return 0
    finally:
        close_all_database_connections()


if __name__ == "__main__":
    sys.exit(main())
