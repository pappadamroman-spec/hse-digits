"""Store digit predictions and reviewed labels in PostgreSQL."""

from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row


PAGE_SIZE = 12

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    pixels smallint[] NOT NULL CHECK (cardinality(pixels) = 64),
    predicted_digit smallint NOT NULL CHECK (predicted_digit BETWEEN 0 AND 9),
    model_version text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    prediction_id bigint PRIMARY KEY REFERENCES predictions(id) ON DELETE CASCADE,
    actual_digit smallint NOT NULL CHECK (actual_digit BETWEEN 0 AND 9),
    reviewed_at timestamptz NOT NULL DEFAULT now()
);
"""


@contextmanager
def connect(database_url):
    with psycopg.connect(database_url, row_factory=dict_row, connect_timeout=3) as connection:
        connection.execute("SET TIME ZONE 'UTC'")
        yield connection


def initialize(database_url):
    with connect(database_url) as connection:
        connection.execute(SCHEMA)


def save_prediction(database_url, pixels, digit, model_version):
    with connect(database_url) as connection:
        row = connection.execute(
            """
            INSERT INTO predictions (pixels, predicted_digit, model_version)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (pixels, digit, model_version),
        ).fetchone()
    return row["id"]


def save_feedback(database_url, prediction_id, actual_digit):
    with connect(database_url) as connection:
        result = connection.execute(
            """
            INSERT INTO feedback (prediction_id, actual_digit)
            SELECT id, %s FROM predictions WHERE id = %s
            ON CONFLICT (prediction_id) DO UPDATE
              SET actual_digit = EXCLUDED.actual_digit, reviewed_at = now()
            """,
            (actual_digit, prediction_id),
        )
        return result.rowcount == 1


def read_history(database_url, page):
    with connect(database_url) as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        counts = connection.execute(
            """
            SELECT predicted_digit, actual_digit, COUNT(*) AS quantity
            FROM predictions
            LEFT JOIN feedback ON feedback.prediction_id = predictions.id
            GROUP BY predicted_digit, actual_digit
            ORDER BY quantity DESC, actual_digit, predicted_digit
            """
        ).fetchall()
        total = sum(row["quantity"] for row in counts)
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(page, pages)
        history = connection.execute(
            """
            SELECT predictions.*, feedback.actual_digit
            FROM predictions
            LEFT JOIN feedback ON feedback.prediction_id = predictions.id
            ORDER BY predictions.id DESC
            LIMIT %s OFFSET %s
            """,
            (PAGE_SIZE, (page - 1) * PAGE_SIZE),
        ).fetchall()

    reviewed = [row for row in counts if row["actual_digit"] is not None]
    errors = [row for row in reviewed if row["actual_digit"] != row["predicted_digit"]]
    reviewed_count = sum(row["quantity"] for row in reviewed)
    error_count = sum(row["quantity"] for row in errors)
    return {
        "attempts": history,
        "total": total,
        "page": page,
        "pages": pages,
        "reviewed": reviewed_count,
        "correct": reviewed_count - error_count,
        "errors": errors,
    }
