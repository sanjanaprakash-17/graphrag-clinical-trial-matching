"""Export the knowledge graph for Neo4j (CSV files + Cypher load script), and optionally load it.

Writes data/processed/neo4j/{nodes_<Label>.csv, rels.csv, load.cypher}.
Optional live load:  python scripts/05b_export_neo4j.py --load bolt://localhost:7687 neo4j <password>

The experiments in scripts/03 use the equivalent in-memory graph (ctmatch.graph.TrialGraph); this
export lets the same graph be inspected/queried in Neo4j (e.g. Neo4j Desktop or free Aura).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import read_jsonl  # noqa: E402
from ctmatch.extract import Lexicon, parse_trial_graph_record  # noqa: E402
from ctmatch.graph import TrialGraph  # noqa: E402

CYPHER_TEMPLATE = """// Load with Neo4j browser after copying the CSVs to the Neo4j import directory.
CREATE CONSTRAINT trial_id IF NOT EXISTS FOR (n:ClinicalTrial) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT crit_id IF NOT EXISTS FOR (n:EligibilityCriterion) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT cond_id IF NOT EXISTS FOR (n:Condition) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT drug_id IF NOT EXISTS FOR (n:Drug) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT gene_id IF NOT EXISTS FOR (n:Gene) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT var_id IF NOT EXISTS FOR (n:Variant) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT hist_id IF NOT EXISTS FOR (n:Histology) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT line_id IF NOT EXISTS FOR (n:TherapyLine) REQUIRE n.key IS UNIQUE;
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", nargs=3, metavar=("URI", "USER", "PASSWORD"))
    args = ap.parse_args()
    proc = ROOT / "data" / "processed"
    corpus = read_jsonl(proc / "corpus.jsonl")
    lex = Lexicon(corpus)
    records = read_jsonl(proc / "graph_records.jsonl")
    graph = TrialGraph(records, lex)

    out = proc / "neo4j"
    out.mkdir(exist_ok=True)
    nodes: dict[str, set[str]] = defaultdict(set)
    rels: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for sl, sk, rel, dl, dk in graph.edge_rows():
        nodes[sl].add(sk)
        nodes[dl].add(dk)
        rels[rel].append((sl, sk, dl, dk))
    for label, keys in nodes.items():
        with open(out / f"nodes_{label}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key"])
            w.writerows([[k] for k in sorted(keys)])
    # criterion properties
    with open(out / "criteria_props.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "text", "polarity", "numeric", "window", "uncertain"])
        for tid, r in graph.rec.items():
            for i, c in enumerate(r["criteria"]):
                w.writerow([f"{tid}#{i}", c["text"], c["polarity"], json.dumps(c["numeric"]),
                            json.dumps(c["window"]), c["uncertain"]])
    cypher = [CYPHER_TEMPLATE]
    for label in nodes:
        cypher.append(f"LOAD CSV WITH HEADERS FROM 'file:///nodes_{label}.csv' AS r MERGE (:{label} {{key: r.key}});")
    cypher.append("LOAD CSV WITH HEADERS FROM 'file:///criteria_props.csv' AS r MATCH (c:EligibilityCriterion {key: r.key}) "
                  "SET c.text = r.text, c.polarity = r.polarity, c.numeric = r.numeric, c.window = r.window, c.uncertain = r.uncertain;")
    for rel, rows in rels.items():
        sl, _, dl, _ = rows[0]
        with open(out / f"rel_{rel}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["src", "dst"])
            w.writerows([[r[1], r[3]] for r in rows])
        cypher.append(f"LOAD CSV WITH HEADERS FROM 'file:///rel_{rel}.csv' AS r "
                      f"MATCH (a:{sl} {{key: r.src}}), (b:{dl} {{key: r.dst}}) MERGE (a)-[:{rel}]->(b);")
    (out / "load.cypher").write_text("\n".join(cypher), encoding="utf-8")
    print(f"Wrote Neo4j export to {out}: {sum(len(v) for v in nodes.values())} nodes, "
          f"{sum(len(v) for v in rels.values())} relationships")

    if args.load:
        from neo4j import GraphDatabase

        uri, user, pw = args.load
        driver = GraphDatabase.driver(uri, auth=(user, pw))
        with driver.session() as s:
            for stmt in CYPHER_TEMPLATE.strip().splitlines():
                if stmt.startswith("CREATE"):
                    s.run(stmt)
            for rel, rows in rels.items():
                sl, _, dl, _ = rows[0]
                for i in range(0, len(rows), 5000):
                    batch = [{"a": r[1], "b": r[3]} for r in rows[i:i + 5000]]
                    s.run(f"UNWIND $rows AS r MERGE (a:{sl} {{key: r.a}}) MERGE (b:{dl} {{key: r.b}}) "
                          f"MERGE (a)-[:{rel}]->(b)", rows=batch)
        print("Loaded into Neo4j.")


if __name__ == "__main__":
    main()
