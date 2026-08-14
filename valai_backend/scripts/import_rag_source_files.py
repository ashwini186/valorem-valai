#!/usr/bin/env python3
"""
Import Valorem RAG source-file URLs from the Master_RAG_Document_Dump .xls file.

The uploaded .xls is actually an HTML table with these columns:
Company | Category | Document Title | File URL | Upload Date

Usage on server:
    python3 import_rag_source_files.py /home/ubuntu/Master_RAG_Document_Dump_2026-06-12.xls

DB env vars supported:
    DB_NAME, DB_USER, DB_PASSWORD, DB_HOST, DB_PORT
If DB_PASSWORD is not set, the script asks for it securely.
"""

import os
import re
import sys
import getpass
from pathlib import Path
from html.parser import HTMLParser
from typing import List

import psycopg2
from psycopg2.extras import execute_values


DB_NAME = os.getenv("DB_NAME", "valai_rag")
DB_USER = os.getenv("DB_USER", "valai_user")
DB_PASSWORD = os.getenv("DB_PASSWORD") or getpass.getpass("Password for DB user: ")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")


class HtmlTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: List[List[str]] = []
        self.current_row: List[str] = []
        self.current_cell: List[str] = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self.current_row = []
        elif tag in {"td", "th"}:
            self.in_cell = True
            self.current_cell = []

    def handle_data(self, data):
        if self.in_cell:
            self.current_cell.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"td", "th"}:
            value = "".join(self.current_cell)
            value = re.sub(r"\s+", " ", value).strip()
            self.current_row.append(value)
            self.in_cell = False
        elif tag == "tr":
            if self.current_row:
                self.rows.append(self.current_row)


def normalize_source_key(text: str) -> str:
    if not text:
        return ""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def file_extension_from_url(url: str) -> str:
    if not url:
        return ""
    clean = url.split("?")[0].split("#")[0]
    if "." not in clean:
        return ""
    return clean.rsplit(".", 1)[-1].lower()[:12]


def parse_source_dump(path: str):
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    parser = HtmlTableParser()
    parser.feed(raw)

    if not parser.rows or len(parser.rows) < 2:
        raise RuntimeError("No table rows found in source dump.")

    header = [h.strip().lower() for h in parser.rows[0]]
    required = ["company", "category", "document title", "file url", "upload date"]
    if header[:5] != required:
        print("WARNING: Unexpected header:", parser.rows[0])

    records = []
    skipped = 0

    for row in parser.rows[1:]:
        if len(row) < 4:
            skipped += 1
            continue

        company = row[0].strip()
        category = row[1].strip()
        document_title = row[2].strip()
        file_url = row[3].strip()
        upload_date = row[4].strip() if len(row) > 4 else ""

        if not company or not category or not document_title or not file_url:
            skipped += 1
            continue

        company_norm = normalize_source_key(company)
        category_norm = normalize_source_key(category)
        document_norm = normalize_source_key(document_title)
        file_ext = file_extension_from_url(file_url)
        source_key = f"{company_norm}|{category_norm}|{document_norm}|{file_url}"

        records.append((
            source_key,
            company,
            company_norm,
            category,
            category_norm,
            document_title,
            document_norm,
            file_url,
            upload_date,
            file_ext,
        ))

    return records, skipped


def dedupe_records(records):
    """
    PostgreSQL cannot run ON CONFLICT DO UPDATE twice for the same key
    inside a single INSERT statement. The source dump may contain duplicate
    rows, so keep only the latest occurrence per source_key before importing.
    """
    deduped_by_key = {}
    duplicate_count = 0

    for record in records:
        source_key = record[0]
        if source_key in deduped_by_key:
            duplicate_count += 1
        deduped_by_key[source_key] = record

    return list(deduped_by_key.values()), duplicate_count


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 import_rag_source_files.py /path/to/Master_RAG_Document_Dump_2026-06-12.xls")
        sys.exit(1)

    path = sys.argv[1]
    records, skipped = parse_source_dump(path)
    original_count = len(records)
    records, duplicate_count = dedupe_records(records)

    if not records:
        raise RuntimeError("No valid source records parsed.")

    conn = psycopg2.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT,
    )
    conn.autocommit = False

    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS rag_source_files (
                    id BIGSERIAL PRIMARY KEY,
                    source_key TEXT NOT NULL UNIQUE,
                    company_name TEXT NOT NULL,
                    company_norm TEXT NOT NULL,
                    category TEXT NOT NULL,
                    category_norm TEXT NOT NULL,
                    document_title TEXT NOT NULL,
                    document_norm TEXT NOT NULL,
                    file_url TEXT NOT NULL,
                    upload_date TEXT,
                    file_ext TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)

            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_source_files_company_norm ON rag_source_files(company_norm);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_source_files_category_norm ON rag_source_files(category_norm);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_source_files_document_norm ON rag_source_files(document_norm);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rag_source_files_url ON rag_source_files(file_url);")

            execute_values(
                cur,
                """
                INSERT INTO rag_source_files (
                    source_key,
                    company_name,
                    company_norm,
                    category,
                    category_norm,
                    document_title,
                    document_norm,
                    file_url,
                    upload_date,
                    file_ext
                ) VALUES %s
                ON CONFLICT (source_key) DO UPDATE SET
                    company_name = EXCLUDED.company_name,
                    company_norm = EXCLUDED.company_norm,
                    category = EXCLUDED.category,
                    category_norm = EXCLUDED.category_norm,
                    document_title = EXCLUDED.document_title,
                    document_norm = EXCLUDED.document_norm,
                    file_url = EXCLUDED.file_url,
                    upload_date = EXCLUDED.upload_date,
                    file_ext = EXCLUDED.file_ext,
                    updated_at = NOW();
                """,
                records,
                page_size=1000,
            )

            cur.execute("SELECT COUNT(*) FROM rag_source_files;")
            total = cur.fetchone()[0]

        conn.commit()
        print(f"Parsed records before dedupe: {original_count}")
        print(f"Duplicate rows removed: {duplicate_count}")
        print(f"Parsed records imported: {len(records)}")
        print(f"Skipped rows: {skipped}")
        print(f"Total rows in rag_source_files: {total}")
        print("Import completed successfully.")

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
