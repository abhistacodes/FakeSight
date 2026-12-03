
from torchvision import transforms


def test_transforms():
    """
    Preprocessing used by the original ConvNeXtV2 detector.
    """

    return transforms.Compose([
        transforms.Resize(288),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])
