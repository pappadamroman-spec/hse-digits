"""Train the digit classifier and prepare canvas input for inference."""

import pickle
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_PATH = Path(__file__).with_name("model.pkl")
MODEL_VERSION = "digits-logreg-v1"
CANVAS_SIZE = 56


def train_model():
    features, digits = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        features, digits, test_size=0.2, random_state=42, stratify=digits
    )
    model = make_pipeline(
        StandardScaler(), LogisticRegression(solver="saga", max_iter=1000, random_state=42)
    )
    model.fit(x_train, y_train)
    return model, x_test, y_test


def canvas_features(pixels):
    from PIL import Image

    if (
        not isinstance(pixels, list)
        or len(pixels) != CANVAS_SIZE ** 2
        or any(type(pixel) is not int or not 0 <= pixel <= 255 for pixel in pixels)
    ):
        raise ValueError("Не удалось прочитать рисунок. Попробуйте ещё раз.")

    image = Image.frombytes("L", (CANVAS_SIZE, CANVAS_SIZE), bytes(pixels))
    bounds = image.point(lambda value: 255 if value >= 32 else 0).getbbox()
    if not bounds or max(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 6:
        raise ValueError("Нарисуйте одну цифру на холсте.")

    digit = image.crop(bounds)
    scale = 28 / max(digit.size)
    size = tuple(max(1, round(length * scale)) for length in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)
    centered = Image.new("L", (32, 32))
    centered.paste(digit, ((32 - size[0]) // 2, (32 - size[1]) // 2))
    downscaled = centered.resize((8, 8), Image.Resampling.BOX)
    return [round(value * 16 / 255) for value in downscaled.tobytes()]


def read_model(path=MODEL_PATH):
    # This file is generated locally by this module from the bundled dataset.
    with path.open("rb") as model_file:
        return pickle.load(model_file)


if __name__ == "__main__":
    model, x_test, y_test = train_model()
    accuracy = model.score(x_test, y_test)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump((model, MODEL_VERSION, accuracy), model_file)
    print(f"Модель {MODEL_VERSION} сохранена. Точность на тестовой выборке: {accuracy:.1%}")
