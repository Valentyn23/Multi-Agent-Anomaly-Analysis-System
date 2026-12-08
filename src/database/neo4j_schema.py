"""Керування схемою, обмеженнями (constraints) та індексами у Neo4j 5.x.

Забезпечує створення та верифікацію схеми графової бази даних для аналізу
мережевих зв'язків між учасниками торгів Prozorro.
"""

from typing import List
from src.database.neo4j import get_neo4j_session


# Neo4j 5.x Constraints definition
NEO4J_CONSTRAINTS = [
    # Унікальність бізнес-ідентифікаторів компаній
    (
        "cmp_edrpou_unique",
        "CREATE CONSTRAINT cmp_edrpou_unique IF NOT EXISTS "
        "FOR (c:Company) REQUIRE c.edrpou IS UNIQUE;"
    ),
    # Унікальність ідентифікаторів замовників
    (
        "pe_edrpou_unique",
        "CREATE CONSTRAINT pe_edrpou_unique IF NOT EXISTS "
        "FOR (pe:ProcuringEntity) REQUIRE pe.edrpou IS UNIQUE;"
    ),
    # Унікальність тендерів за офіційним Prozorro ID
    (
        "tender_prozorro_id_unique",
        "CREATE CONSTRAINT tender_prozorro_id_unique IF NOT EXISTS "
        "FOR (t:Tender) REQUIRE t.prozorro_id IS UNIQUE;"
    ),
    # Унікальність внутрішнього ID фізичної особи
    (
        "person_id_unique",
        "CREATE CONSTRAINT person_id_unique IF NOT EXISTS "
        "FOR (p:Person) REQUIRE p.person_id IS UNIQUE;"
    ),
    # Унікальність ідентифікатора адреси
    (
        "address_id_unique",
        "CREATE CONSTRAINT address_id_unique IF NOT EXISTS "
        "FOR (a:Address) REQUIRE a.address_id IS UNIQUE;"
    ),
    # Унікальність ідентифікатора лота
    (
        "lot_prozorro_id_unique",
        "CREATE CONSTRAINT lot_prozorro_id_unique IF NOT EXISTS "
        "FOR (l:Lot) REQUIRE l.prozorro_id IS UNIQUE;"
    ),
]

# Neo4j 5.x B-tree Indexes definition
NEO4J_INDEXES = [
    (
        "cmp_name_idx",
        "CREATE INDEX cmp_name_idx IF NOT EXISTS FOR (c:Company) ON (c.name);"
    ),
    (
        "tender_cpv_idx",
        "CREATE INDEX tender_cpv_idx IF NOT EXISTS FOR (t:Tender) ON (t.cpv_code);"
    ),
    (
        "tender_status_idx",
        "CREATE INDEX tender_status_idx IF NOT EXISTS FOR (t:Tender) ON (t.status);"
    ),
    (
        "person_name_idx",
        "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.full_name);"
    ),
    (
        "address_locality_idx",
        "CREATE INDEX address_locality_idx IF NOT EXISTS FOR (a:Address) ON (a.locality);"
    ),
    (
        "lot_status_idx",
        "CREATE INDEX lot_status_idx IF NOT EXISTS FOR (l:Lot) ON (l.status);"
    ),
]


def setup_neo4j_schema() -> dict[str, List[str]]:
    """Створює обов'язкові обмеження унікальності та індекси в Neo4j 5.x.

    Returns:
        dict: Словник зі списками застосованих constraints та indexes.
    """
    applied_constraints = []
    applied_indexes = []

    with get_neo4j_session() as session:
        for name, query in NEO4J_CONSTRAINTS:
            session.run(query)
            applied_constraints.append(name)

        for name, query in NEO4J_INDEXES:
            session.run(query)
            applied_indexes.append(name)

    return {
        "constraints": applied_constraints,
        "indexes": applied_indexes,
    }


def verify_neo4j_schema() -> dict[str, list[str]]:
    """Отримує поточні активні constraints та індекси з Neo4j."""
    with get_neo4j_session() as session:
        constraints_result = session.run("SHOW CONSTRAINTS").data()
        indexes_result = session.run("SHOW INDEXES").data()

        constraint_names = [c["name"] for c in constraints_result]
        index_names = [i["name"] for i in indexes_result]

        return {
            "constraints": constraint_names,
            "indexes": index_names,
        }
