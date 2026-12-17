"""Распознавание рукописных цифр с историей в SQLite."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from model import train_model


DATABASE_PATH = Path(__file__).resolve().with_name("digits.db")

CREATE_PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    sample_index INTEGER NOT NULL CHECK (sample_index >= 0),
    actual_digit INTEGER NOT NULL CHECK (actual_digit BETWEEN 0 AND 9),
    predicted_digit INTEGER NOT NULL CHECK (predicted_digit BETWEEN 0 AND 9),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


def save_prediction(sample_index, actual_digit, predicted_digit):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection, connection:
        connection.execute(CREATE_PREDICTIONS)
        connection.execute(
            """
            INSERT INTO predictions (sample_index, actual_digit, predicted_digit)
            VALUES (?, ?, ?)
            """,
            (sample_index, actual_digit, predicted_digit),
        )


def show_history():
    with closing(sqlite3.connect(DATABASE_PATH)) as connection, connection:
        connection.execute(CREATE_PREDICTIONS)
        rows = connection.execute(
            """
            SELECT id, sample_index, actual_digit, predicted_digit, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()
        total, correct = connection.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(actual_digit = predicted_digit), 0)
            FROM predictions
            """
        ).fetchone()

    if not rows:
        print("История пока пуста. Запусти python main.py, чтобы распознать цифру.")
        return

    print("Последние предсказания")
    for record_id, index, actual, predicted, created_at in rows:
        print(f"{record_id}. Пример {index}: ответ {predicted}, верная цифра {actual}, {created_at} UTC")
    print(f"Всего записей: {total}. Правильных ответов: {correct}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--sample", type=int, default=0, help="Номер примера в тестовой выборке")
    options.add_argument("--history", action="store_true", help="Прочитать историю из SQLite")
    args = parser.parse_args()

    if args.history:
        show_history()
        return

    model, x_test, y_test = train_model()
    if not 0 <= args.sample < len(x_test):
        parser.error(f"номер примера должен быть от 0 до {len(x_test) - 1}")

    actual_digit = int(y_test[args.sample])
    predicted_digit = int(model.predict(x_test[[args.sample]])[0])
    save_prediction(args.sample, actual_digit, predicted_digit)

    print(f"Точность на тестовой выборке ({len(x_test)} изображений): {model.score(x_test, y_test):.1%}")
    print(f"Тестовый пример: {args.sample}")
    print(f"Ответ модели: {predicted_digit}")
    print(f"Правильная цифра: {actual_digit}")
    print(f"Результат записан в {DATABASE_PATH}")


if __name__ == "__main__":
    main()
