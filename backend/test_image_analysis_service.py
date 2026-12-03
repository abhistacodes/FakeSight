
from backend.services.image_analysis_service import ImageAnalysisService


def main():

    print("=" * 60)
    print("FAKESIGHT - UNIFIED IMAGE ANALYSIS TEST")
    print("=" * 60)

    analyzer = ImageAnalysisService()

    image_path = "evaluation/test_images/test.jpg"

    print("\nAnalyzing image...\n")

    result = analyzer.analyze(image_path)

    print("Analysis result:")
    print(result)


if __name__ == "__main__":
    main()
