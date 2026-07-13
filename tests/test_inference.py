from pathlib import Path

from src.inference import predict


# Use a real validation image from your dataset
TEST_IMAGE = (
    Path("data")
    / "raw"
    / "PlantVillage"
    / "val"
    / "Tomato___healthy"
    / "01f98912-9627-4ce0-8f0f-e451b7acbb6c___RS_HL 0509.JPG"
)


def test_predict_success():
    result = predict(TEST_IMAGE)

    assert result["success"] is True


def test_prediction_exists():
    result = predict(TEST_IMAGE)

    assert isinstance(result["prediction"], str)


def test_confidence_range():
    result = predict(TEST_IMAGE)

    assert 0 <= result["confidence"] <= 100


def test_top3_predictions():
    result = predict(TEST_IMAGE)

    assert len(result["top3"]) == 3


def test_unknown_flag():
    result = predict(TEST_IMAGE)

    assert isinstance(result["unknown"], bool)


def test_prediction_id():
    result = predict(TEST_IMAGE)

    assert len(result["prediction_id"]) > 10


def test_timestamp_exists():
    result = predict(TEST_IMAGE)

    assert result["timestamp"] != ""


def test_invalid_image():
    result = predict("image_that_does_not_exist.jpg")

    assert result["success"] is False