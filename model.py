import segmentation_models_pytorch as smp


def build_unet():
    # Match the notebook's get_model("pretrained_unet") definition.
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,  # All parameters are restored from the checkpoint.
        in_channels=1,
        classes=4,
        activation=None,
    )


def build_fpn():
    # Match the notebook's get_model("additional_fpn") definition.
    return smp.FPN(
        encoder_name="efficientnet-b2",
        encoder_weights=None,  # All parameters are restored from the checkpoint.
        in_channels=1,
        classes=4,
        decoder_dropout=0.1,
        activation=None,
    )
