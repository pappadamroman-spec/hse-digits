import os
import unittest
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
from PIL import Image, ImageDraw
from psycopg import sql
from psycopg.conninfo import make_conninfo

import storage
from app import create_app
from model import canvas_features


def drawn_seven():
    image = Image.new("L", (56, 56))
    ImageDraw.Draw(image).line([(12, 12), (43, 12), (23, 45)], fill=255, width=5)
    return list(image.tobytes())


class CanvasTests(unittest.TestCase):
    def test_preprocesses_a_stroke_to_model_input(self):
        pixels = canvas_features(drawn_seven())
        self.assertEqual(len(pixels), 64)
        self.assertTrue(all(0 <= pixel <= 16 for pixel in pixels))
        self.assertGreater(max(pixels), 0)

    def test_rejects_empty_and_malformed_input(self):
        for pixels in (None, [], [0] * (56 * 56), [True] * (56 * 56), [256] * (56 * 56)):
            with self.subTest(pixels_type=type(pixels)), self.assertRaises(ValueError):
                canvas_features(pixels)


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to test PostgreSQL")
class PostgreSQLFlowTests(unittest.TestCase):
    def setUp(self):
        root_url = os.environ["TEST_DATABASE_URL"]
        schema = sql.Identifier("test_digits_" + uuid4().hex)
        admin = psycopg.connect(root_url, autocommit=True)
        self.addCleanup(admin.close)
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(admin.execute, sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
        self.database_url = make_conninfo(root_url, options=f"-c search_path={schema.as_string()}")
        self.client = create_app(self.database_url).test_client()

    def test_recognition_correction_and_statistics(self):
        self.assertEqual(self.client.get("/health").json, {"status": "ok"})
        self.assertIn("Пока нет попыток", self.client.get("/history").get_data(as_text=True))
        self.assertEqual(self.client.post("/predict", json={"pixels": []}).status_code, 400)

        recognition = self.client.post("/predict", json={"pixels": drawn_seven()})
        self.assertEqual(recognition.status_code, 201)
        digit = recognition.json["digit"]
        self.assertIn(digit, range(10))
        self.assertEqual(len(recognition.json["pixels"]), 64)
        anchor = urlsplit(recognition.json["history_url"]).fragment
        prediction_id = int(anchor.removeprefix("attempt-"))
        feedback_url = f"/history/{prediction_id}/feedback"

        self.assertEqual(self.client.post(feedback_url, data={"actual_digit": 10}).status_code, 400)
        self.assertEqual(self.client.post("/history/999/feedback", data={"actual_digit": 2}).status_code, 404)
        correction = (digit + 1) % 10
        reviewed = self.client.post(feedback_url, data={"actual_digit": correction}, follow_redirects=True)
        self.assertIn(f"{correction} → {digit}", reviewed.get_data(as_text=True))
        stats = storage.read_history(self.database_url, 1)
        self.assertEqual((stats["total"], stats["reviewed"], stats["correct"]), (1, 1, 0))

        confirmed = self.client.post(feedback_url, data={"actual_digit": digit})
        self.assertEqual(confirmed.status_code, 303)
        stats = storage.read_history(self.database_url, 1)
        self.assertEqual((stats["total"], stats["reviewed"], stats["correct"]), (1, 1, 1))
        self.assertEqual(stats["errors"], [])

    def test_history_paginates_without_losing_older_attempts(self):
        pixels = canvas_features(drawn_seven())
        ids = [
            storage.save_prediction(self.database_url, pixels, 7, "test-model")
            for _ in range(storage.PAGE_SIZE + 1)
        ]
        first_page = self.client.get("/history").get_data(as_text=True)
        self.assertIn(f'id="attempt-{ids[-1]}"', first_page)
        self.assertNotIn(f'id="attempt-{ids[0]}"', first_page)
        second_page = self.client.get("/history?page=2").get_data(as_text=True)
        self.assertIn(f'id="attempt-{ids[0]}"', second_page)


if __name__ == "__main__":
    unittest.main()
