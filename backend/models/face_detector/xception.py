
import timm


def build_model():
    """
    Build the exact Xception architecture used by the
    pretrained FakeSight face-manipulation checkpoint.
    """
    model = timm.create_model(
        "legacy_xception",
        pretrained=False,
        num_classes=2
    )

    return model
