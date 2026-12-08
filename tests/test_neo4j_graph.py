"""Тести для графової моделі Neo4j 5.x, constraints, relationships та Cypher-запитів."""

import pytest
from neo4j.exceptions import ConstraintError

from src.database.neo4j import get_neo4j_session
from src.database.neo4j_schema import verify_neo4j_schema


def test_neo4j_schema_constraints_and_indexes() -> None:
    """Перевірка наявності створених constraints та індексів у Neo4j 5.x."""
    schema = verify_neo4j_schema()
    constraints = schema["constraints"]
    indexes = schema["indexes"]

    # Перевірка ключових constraints
    assert "cmp_edrpou_unique" in constraints
    assert "tender_prozorro_id_unique" in constraints
    assert "pe_edrpou_unique" in constraints
    assert "person_id_unique" in constraints
    assert "address_id_unique" in constraints

    # Перевірка ключових індексів
    assert any("cmp_name_idx" in idx for idx in indexes)
    assert any("tender_cpv_idx" in idx for idx in indexes)


def test_neo4j_nodes_exist() -> None:
    """Перевірка коректного створення всіх базових типів вузлів у графі."""
    with get_neo4j_session() as session:
        counts = session.run(
            """
            RETURN
                count { MATCH (:Company) } AS companies,
                count { MATCH (:Tender) } AS tenders,
                count { MATCH (:Person) } AS persons,
                count { MATCH (:Address) } AS addresses,
                count { MATCH (:ProcuringEntity) } AS procuring_entities
            """
        ).single()

        assert counts is not None
        assert counts["companies"] >= 5
        assert counts["tenders"] >= 5
        assert counts["persons"] >= 3
        assert counts["addresses"] >= 2
        assert counts["procuring_entities"] >= 2


def test_neo4j_relationships_exist() -> None:
    """Перевірка наявності всіх типів зв'язків первинної проекції."""
    with get_neo4j_session() as session:
        rel_counts = session.run(
            """
            RETURN
                count { MATCH ()-[:PARTICIPATED_IN]->() } AS participations,
                count { MATCH ()-[:WON]->() } AS wins,
                count { MATCH ()-[:DIRECTS]->() } AS directions,
                count { MATCH ()-[:LOCATED_AT]->() } AS locations,
                count { MATCH ()-[:ANNOUNCED]->() } AS announcements
            """
        ).single()

        assert rel_counts is not None
        assert rel_counts["participations"] >= 8
        assert rel_counts["wins"] >= 4
        assert rel_counts["directions"] >= 4
        assert rel_counts["locations"] >= 7
        assert rel_counts["announcements"] >= 5


def test_neo4j_uniqueness_constraint_enforced() -> None:
    """Перевірка дотримання обмеження унікальності на рівні графа Neo4j."""
    with get_neo4j_session() as session:
        # Спроба створити нову компанію з уже існуючим ЄДРПОУ '11111111'
        with pytest.raises(ConstraintError):
            session.run(
                "CREATE (c:Company {edrpou: '11111111', name: '[FAIL] Duplicate Company'})"
            )


def test_neo4j_co_participation_cypher_query() -> None:
    """Перевірка обчислення спільної участі (co-bidding) через Cypher без матеріалізованого зв'язку."""
    with get_neo4j_session() as session:
        result = session.run(
            """
            MATCH (c1:Company)-[:PARTICIPATED_IN]->(t:Tender)<-[:PARTICIPATED_IN]-(c2:Company)
            WHERE c1.edrpou < c2.edrpou
            RETURN c1.name AS company_1, c2.name AS company_2, count(t) AS shared_tenders
            ORDER BY shared_tenders DESC
            """
        ).data()

        assert len(result) > 0
        # Перевірка, що серед пар спільної участі виявлено підозрілу пару ТОВ Альфа Буд Інвест та ТОВ Бета Буд Комплекс
        alfa_beta = next(
            (
                row
                for row in result
                if ("Альфа Буд" in row["company_1"] or "Альфа Буд" in row["company_2"])
                and ("Бета Буд" in row["company_1"] or "Бета Буд" in row["company_2"])
            ),
            None,
        )
        assert alfa_beta is not None
        assert alfa_beta["shared_tenders"] >= 2


def test_neo4j_shared_address_detection() -> None:
    """Перевірка виявлення компаній за спільною адресою реєстрації через графовий запит."""
    with get_neo4j_session() as session:
        records = session.run(
            """
            MATCH (c1:Company)-[:LOCATED_AT]->(a:Address)<-[:LOCATED_AT]-(c2:Company)
            WHERE c1.edrpou < c2.edrpou
            RETURN c1.name AS c1_name, c2.name AS c2_name, a.full_address AS address
            """
        ).data()

        assert len(records) > 0
        alpha_beta_pair = [
            r for r in records
            if ("Альфа Буд" in r["c1_name"] and "Бета Буд" in r["c2_name"])
            or ("Бета Буд" in r["c1_name"] and "Альфа Буд" in r["c2_name"])
        ]
        assert len(alpha_beta_pair) == 1
        assert "Хрещатик" in alpha_beta_pair[0]["address"]


def test_neo4j_affiliated_person_detection() -> None:
    """Перевірка виявлення зв'язаних осіб, які керують або володіють кількома компаніями."""
    with get_neo4j_session() as session:
        records = session.run(
            """
            MATCH (p:Person)-[r1:DIRECTS]->(c1:Company), (p)-[r2:DIRECTS]->(c2:Company)
            WHERE c1.edrpou < c2.edrpou
            RETURN p.full_name AS person, c1.name AS c1, r1.role AS role_1, c2.name AS c2, r2.role AS role_2
            """
        ).data()

        assert len(records) >= 1
        melnyk_record = next(r for r in records if "Мельник" in r["person"])
        assert melnyk_record is not None
        roles = {melnyk_record["role_1"], melnyk_record["role_2"]}
        assert "director" in roles
        assert "founder" in roles
