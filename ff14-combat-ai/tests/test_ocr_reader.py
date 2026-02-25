"""Synthetic tests for OCRReader text/number extraction and preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

from src.perception.ocr_reader import OCRReader


def _make_text_image(text: str, width: int = 260, height: int = 72) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (18, 18, 18)
    cv2.putText(
        image,
        text,
        (10, int(height * 0.65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return image


def test_read_text_fire_iv() -> None:
    reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
    image = _make_text_image("Fire IV")

    text = reader.read_text(image, preprocess="light_on_dark")

    assert "fire" in text.lower()
    assert "iv" in text.lower()


def test_read_number_decimal() -> None:
    reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
    image = _make_text_image("12.5", width=160, height=70)

    value = reader.read_number(image)

    assert value is not None
    assert abs(value - 12.5) < 0.001


def test_read_text_empty_image_returns_empty() -> None:
    reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
    image = np.zeros((64, 200, 3), dtype=np.uint8)

    text = reader.read_text(image, preprocess="default")

    assert text == ""


def test_preprocessing_modes_produce_different_images() -> None:
    reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
    image = _make_text_image("Fire IV")

    light_dark = reader.preprocess_image(image, mode="light_on_dark")
    dark_light = reader.preprocess_image(image, mode="dark_on_light")

    assert light_dark.shape == dark_light.shape
    assert not np.array_equal(light_dark, dark_light)
