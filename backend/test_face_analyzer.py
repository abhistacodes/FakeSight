
from pathlib import Path

from backend.services.face_analyzer import FaceAnalyzer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_IMAGE_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "test_images"
    / "test.jpg"
)


def main():
    print("=" * 60)
    print("       FAKESIGHT - COMPLETE FACE ANALYSIS TEST")
    print("=" * 60)

    analyzer = FaceAnalyzer()

    print("\nAnalyzing image...")
    result = analyzer.analyze(TEST_IMAGE_PATH)

    print("\nAnalysis result:")
    print("Status:", result["status"])
    print("Faces detected:", result["faces_detected"])

    for face in result["results"]:
        print("\nFace ID:", face["face_id"])
        print("Bounding box:", face["bounding_box"])
        print(
            "Detection confidence:",
            f'{face["detection_confidence"]:.4f}'
        )
        print("Prediction:", face["prediction"])
        print("REAL score:", f'{face["real_score"]:.2f}%')
        print("FAKE score:", f'{face["fake_score"]:.2f}%')

    print("\nCOMPLETE FACE ANALYSIS TEST FINISHED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
