
from pathlib import Path

from PIL import Image

from backend.services.face_detector import FaceDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_IMAGE_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "test_images"
    / "test.jpg"
)


def main():
    print("=" * 60)
    print("       FAKESIGHT - YUNET FACE DETECTION TEST")
    print("=" * 60)

    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Test image not found: {TEST_IMAGE_PATH}"
        )

    print("\nInitializing YuNet...")
    detector = FaceDetector()

    print("YuNet initialized successfully!")

    print("\nDetecting faces...")
    faces = detector.detect_faces(TEST_IMAGE_PATH)

    print(f"\nFaces detected: {len(faces)}")

    for face in faces:
        print("\nFace ID:", face["face_id"])
        print("Bounding box:", face["bounding_box"])
        print("Detection confidence:", f'{face["confidence"]:.4f}')

        face_image = Image.fromarray(face["face_image"])

        print("Face crop dimensions:", face_image.size)

        output_path = (
            PROJECT_ROOT
            / "evaluation"
            / "test_images"
            / f'face_{face["face_id"]}.jpg'
        )

        face_image.save(output_path)

        print("Saved crop:", output_path)

    if not faces:
        print(
            "\nNo faces detected. Try an image with a clearly "
            "visible, front-facing face."
        )

    print("\nFACE DETECTION TEST COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
