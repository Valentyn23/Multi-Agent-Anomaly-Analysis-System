"""Графові ознаки компаній та пар компаній на базі Neo4j та Graph Data Science (GDS)."""

import logging
from dataclasses import dataclass
from typing import Dict, Tuple
from uuid import uuid4

from neo4j import Session as Neo4jSession

from src.database.neo4j import get_neo4j_session

logger = logging.getLogger(__name__)


@dataclass
class GraphFeaturesResult:
    """Результат обчислення графових ознак з Neo4j GDS."""

    company_metrics: Dict[str, Dict[str, float | int]]  # ключ — Company.edrpou
    pair_common_neighbors: Dict[Tuple[str, str], int]   # ключ — (edrpou_min, edrpou_max)


_CONTEST_COBID_MATCH = """
    MATCH (c1:Company)
    OPTIONAL MATCH (c1)-[r1:PARTICIPATED_IN]->(t:Tender)<-[r2:PARTICIPATED_IN]-(c2:Company)
    WHERE c1.edrpou <> c2.edrpou
      AND (
          (r1.lot_prozorro_id IS NOT NULL AND r1.lot_prozorro_id = r2.lot_prozorro_id)
          OR (r1.lot_prozorro_id IS NULL AND r2.lot_prozorro_id IS NULL)
      )
"""


def compute_graph_features(neo4j_session: Neo4jSession | None = None) -> GraphFeaturesResult:
    """Обчислює графові ознаки у Neo4j: зв'язки, Degree Centrality, PageRank, спільних сусідів.

    Для побудови графа `Company–Company` використовується тимчасова Cypher-проекція в GDS,
    де ребро `CO_BID` між двома компаніями виникає при участі в спільному тендері або лоті,
    а вага ребра дорівнює кількості спільних конкурсів.
    """
    if neo4j_session is None:
        with get_neo4j_session() as owned_session:
            return compute_graph_features(owned_session)

    company_rows = neo4j_session.run(
        "MATCH (c:Company) RETURN c.edrpou AS edrpou"
    ).data()
    all_edrpous = [r["edrpou"] for r in company_rows if r.get("edrpou")]
    n_companies = len(all_edrpous)

    company_metrics: Dict[str, Dict[str, float | int]] = {
        edrpou: {
            "co_bidding_neighbors_count": 0,
            "degree_centrality": 0.0,
            "pagerank": 0.0,
        }
        for edrpou in all_edrpous
    }
    pair_common_neighbors: Dict[Tuple[str, str], int] = {}

    if n_companies == 0:
        return GraphFeaturesResult(company_metrics=company_metrics, pair_common_neighbors=pair_common_neighbors)

    # Перевіряємо наявність хоча б одного ребра спільної участі перед викликом GDS PageRank
    edge_check = neo4j_session.run(
        """
        MATCH (c1:Company)-[r1:PARTICIPATED_IN]->(:Tender)<-[r2:PARTICIPATED_IN]-(c2:Company)
        WHERE c1.edrpou < c2.edrpou
          AND (
              (r1.lot_prozorro_id IS NOT NULL AND r1.lot_prozorro_id = r2.lot_prozorro_id)
              OR (r1.lot_prozorro_id IS NULL AND r2.lot_prozorro_id IS NULL)
          )
        RETURN count(*) AS cnt
        """
    ).single()

    if not edge_check or edge_check["cnt"] == 0:
        return GraphFeaturesResult(company_metrics=company_metrics, pair_common_neighbors=pair_common_neighbors)

    graph_name = f"tmp_co_bidding_{uuid4().hex[:10]}"
    try:
        neo4j_session.run(
            _CONTEST_COBID_MATCH
            + """
            WITH c1, c2, [x IN collect(DISTINCT coalesce(r1.lot_prozorro_id, t.prozorro_id)) WHERE x IS NOT NULL] AS contests
            WITH gds.graph.project(
                $graph_name,
                c1,
                c2,
                {
                    sourceNodeLabels: labels(c1),
                    targetNodeLabels: CASE WHEN c2 IS NULL THEN [] ELSE labels(c2) END,
                    relationshipType: 'CO_BID',
                    relationshipProperties: CASE WHEN c2 IS NULL THEN {} ELSE {weight: toFloat(size(contests))} END
                }
            ) AS g
            RETURN g.nodeCount AS nodes, g.relationshipCount AS rels
            """,
            graph_name=graph_name,
        ).consume()

        # 1. Кількість зв'язків та Degree Centrality
        deg_rows = neo4j_session.run(
            """
            CALL gds.degree.stream($graph_name)
            YIELD nodeId, score
            RETURN gds.util.asNode(nodeId).edrpou AS edrpou, score
            """,
            graph_name=graph_name,
        ).data()

        denom = float(n_companies - 1) if n_companies > 1 else 1.0
        for row in deg_rows:
            edrpou = row.get("edrpou")
            if edrpou in company_metrics:
                raw_deg = int(round(float(row["score"])))
                company_metrics[edrpou]["co_bidding_neighbors_count"] = raw_deg
                company_metrics[edrpou]["degree_centrality"] = round(raw_deg / denom, 6)

        # 2. PageRank на зваженому графі спільної участі
        pr_rows = neo4j_session.run(
            """
            CALL gds.pageRank.stream($graph_name, {relationshipWeightProperty: 'weight'})
            YIELD nodeId, score
            RETURN gds.util.asNode(nodeId).edrpou AS edrpou, score
            """,
            graph_name=graph_name,
        ).data()

        for row in pr_rows:
            edrpou = row.get("edrpou")
            if edrpou in company_metrics:
                company_metrics[edrpou]["pagerank"] = round(float(row["score"]), 6)

    finally:
        try:
            neo4j_session.run("CALL gds.graph.drop($graph_name, false)", graph_name=graph_name).consume()
        except Exception as exc:
            logger.debug("Не вдалося прибрати тимчасову GDS-проекцію %s: %s", graph_name, exc)

    # 3. Кількість спільних сусідів для пар компаній, які мають спільні участі
    cn_rows = neo4j_session.run(
        """
        MATCH (c1:Company)-[r1a:PARTICIPATED_IN]->(:Tender)<-[r2a:PARTICIPATED_IN]-(c2:Company)
        WHERE c1.edrpou < c2.edrpou
          AND (
              (r1a.lot_prozorro_id IS NOT NULL AND r1a.lot_prozorro_id = r2a.lot_prozorro_id)
              OR (r1a.lot_prozorro_id IS NULL AND r2a.lot_prozorro_id IS NULL)
          )
        WITH DISTINCT c1, c2
        OPTIONAL MATCH (c1)-[ra1:PARTICIPATED_IN]->(:Tender)<-[ra2:PARTICIPATED_IN]-(n:Company)
        WHERE n.edrpou <> c1.edrpou AND n.edrpou <> c2.edrpou
          AND (
              (ra1.lot_prozorro_id IS NOT NULL AND ra1.lot_prozorro_id = ra2.lot_prozorro_id)
              OR (ra1.lot_prozorro_id IS NULL AND ra2.lot_prozorro_id IS NULL)
          )
        WITH c1, c2, n
        OPTIONAL MATCH (c2)-[rb1:PARTICIPATED_IN]->(:Tender)<-[rb2:PARTICIPATED_IN]-(n)
        WHERE n IS NOT NULL
          AND (
              (rb1.lot_prozorro_id IS NOT NULL AND rb1.lot_prozorro_id = rb2.lot_prozorro_id)
              OR (rb1.lot_prozorro_id IS NULL AND rb2.lot_prozorro_id IS NULL)
          )
        WITH c1, c2, [x IN collect(DISTINCT CASE WHEN rb1 IS NOT NULL THEN n.edrpou ELSE NULL END) WHERE x IS NOT NULL] AS common_ns
        RETURN c1.edrpou AS edrpou_1, c2.edrpou AS edrpou_2, size(common_ns) AS common_neighbors
        """
    ).data()

    for row in cn_rows:
        pair_key = (row["edrpou_1"], row["edrpou_2"])
        pair_common_neighbors[pair_key] = int(row["common_neighbors"])

    return GraphFeaturesResult(
        company_metrics=company_metrics,
        pair_common_neighbors=pair_common_neighbors,
    )
