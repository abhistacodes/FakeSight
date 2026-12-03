
import timm


def build_model():
    """
    Build the ConvNeXtV2-Base architecture used by FakeSight.

    pretrained=False because the complete trained weights
    will be loaded from checkpoint_phase2.pth.
    """

    model = timm.create_model(
        "convnextv2_base",
        pretrained=False,
        num_classes=2
    )

    return model
