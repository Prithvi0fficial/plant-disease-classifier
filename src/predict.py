import argparse
from pprint import pprint

from src.inference import predict


def main():
    parser = argparse.ArgumentParser(
        description="Plant Disease Prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to image file"
    )

    args = parser.parse_args()

    result = predict(args.image)

    if not result["success"]:
        print(f"\n❌ Error: {result['message']}")
        return

    print("\n" + "=" * 60)
    print("🌱 PlantSense AI Prediction")
    print("=" * 60)

    print(f"Prediction ID : {result['prediction_id']}")
    print(f"Timestamp     : {result['timestamp']}")
    print(f"Model Version : {result['model_version']}")

    print("\n📌 Prediction")
    print(f"Class         : {result['prediction']}")
    print(f"Confidence    : {result['confidence']}%")
    print(f"Unknown       : {result['unknown']}")

    print("\n🏆 Top Predictions")

    for i, pred in enumerate(result["top3"], start=1):
        print(
            f"{i}. {pred['class']} "
            f"({pred['confidence']}%)"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()