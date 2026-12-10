# Import spaces first so ZeroGPU can patch CUDA before ML libraries load.
import spaces

import gradio as gr
import numpy as np
from PIL import Image

from inference import DEFECT_TYPES, DefectPredictor


predictor = DefectPredictor()


# Distinct display colors for the four defect classes (RGB).
CLASS_COLORS = [
    (255, 70, 70),
    (40, 190, 255),
    (255, 190, 40),
    (180, 90, 255),
]


@spaces.GPU(duration=60)
def run_prediction(input_image):
    if input_image is None:
        raise gr.Error("Please upload an industrial surface image first.")

    gray, masks, counts = predictor.predict(input_image)
    base = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    overlay = base.astype(np.float32)

    mask_outputs = []
    for mask, color in zip(masks, CLASS_COLORS):
        mask_outputs.append(Image.fromarray((mask * 255).astype(np.uint8), mode="L"))
        active = mask.astype(bool)
        if active.any():
            overlay[active] = 0.45 * overlay[active] + 0.55 * np.asarray(color)

    overlay_image = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    lines = ["Prediction completed.", ""]
    for defect in DEFECT_TYPES:
        lines.append(f"{defect}: {counts[defect]:,} predicted pixels")
    lines.append("")
    lines.append(
        "Pixel counts are measured after resizing each predicted mask to the "
        "uploaded image dimensions."
    )
    return overlay_image, *mask_outputs, "\n".join(lines)


with gr.Blocks(title="Industrial Defect Detection") as demo:
    gr.Markdown(
        """
        # Industrial Surface Defect Detection
        Upload a grayscale or color surface image. The application converts it
        to grayscale and predicts four defect classes using the trained
        U-Net + FPN ensemble.
        """
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input surface image")
            predict_button = gr.Button("Detect defects", variant="primary")
        with gr.Column():
            overlay_output = gr.Image(label="Prediction overlay")
            summary_output = gr.Textbox(label="Prediction summary", lines=8)

    gr.Markdown("## Individual predicted masks")
    with gr.Row():
        mask_a = gr.Image(label="defect_a mask", image_mode="L")
        mask_b = gr.Image(label="defect_b mask", image_mode="L")
        mask_c = gr.Image(label="defect_c mask", image_mode="L")
        mask_d = gr.Image(label="defect_d mask", image_mode="L")

    predict_button.click(
        fn=run_prediction,
        inputs=[input_image],
        outputs=[overlay_output, mask_a, mask_b, mask_c, mask_d, summary_output],
    )

    gr.Markdown(
        """
        ---
        **Model details:** 65% FPN (EfficientNet-B2) + 35% U-Net (ResNet34),
        with four-way flip test-time augmentation and class-specific threshold
        and connected-component filtering.
        """
    )


if __name__ == "__main__":
    demo.queue().launch()
