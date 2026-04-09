#!/usr/bin/env python3
"""
setup_demo_db.py
Creates market_data.db with sample SaaS company financials.
Run once before executing mwp_engine.py:  python setup_demo_db.py
"""
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "market_data.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    ticker      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    sector      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS financials (
    ticker      TEXT NOT NULL,
    year        INTEGER NOT NULL,
    revenue_m   REAL,      -- USD millions
    net_income_m REAL,     -- USD millions (negative = loss)
    market_cap_m REAL,     -- USD millions
    PRIMARY KEY (ticker, year),
    FOREIGN KEY (ticker) REFERENCES companies(ticker)
);
"""

COMPANIES = [
    ("CRM",  "Salesforce",          "CRM / Enterprise SaaS"),
    ("SNOW", "Snowflake",           "Data Cloud"),
    ("MDB",  "MongoDB",             "Database-as-a-Service"),
    ("DDOG", "Datadog",             "Observability / DevOps"),
    ("GTLB", "GitLab",              "DevSecOps Platform"),
    ("CFLT", "Confluent",           "Data Streaming"),
    ("ESTC", "Elastic",             "Search & Observability"),
]

FINANCIALS = [
    # ticker,  year,  revenue_m, net_income_m, market_cap_m
    ("CRM",  2022, 26_492.0,  208.0,    153_000.0),
    ("CRM",  2023, 31_352.0, 4_136.0,  202_000.0),
    ("SNOW", 2022,  1_219.0, -797.0,    55_000.0),
    ("SNOW", 2023,  2_067.0, -837.0,    48_000.0),
    ("MDB",  2022,  1_284.0, -370.0,    17_500.0),
    ("MDB",  2023,  1_682.0, -179.0,    24_800.0),
    ("DDOG", 2022,  1_675.0,   51.0,    28_000.0),
    ("DDOG", 2023,  2_128.0,   49.0,    35_000.0),
    ("GTLB", 2022,    424.0, -492.0,     6_200.0),
    ("GTLB", 2023,    589.0, -412.0,     8_100.0),
    ("CFLT", 2022,    586.0, -444.0,     5_400.0),
    ("CFLT", 2023,    777.0, -414.0,     6_900.0),
    ("ESTC", 2022,    909.0, -253.0,     5_800.0),
    ("ESTC", 2023,  1_069.0, -114.0,     7_200.0),
]

def main() -> None:
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    con.executemany("INSERT OR REPLACE INTO companies VALUES (?,?,?)", COMPANIES)
    con.executemany(
        "INSERT OR REPLACE INTO financials VALUES (?,?,?,?,?)", FINANCIALS
    )
    con.commit()
    con.close()
    print(f"Created {DB}  ({len(COMPANIES)} companies, {len(FINANCIALS)} rows)")

if __name__ == "__main__":
    main()
