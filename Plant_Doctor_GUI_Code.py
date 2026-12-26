import json
import tempfile
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from ultralytics import YOLO


# ---------------------------------------------------------
# Plant Doctor: model loading
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

print("Loading Plant Doctor AI models...")

classifier = tf.keras.models.load_model(
    BASE_DIR / "mobilenetv2_finetuned_best.keras",
    compile=False
)

unet = tf.keras.models.load_model(
    BASE_DIR / "disease_segmentation_unet.keras",
    compile=False
)

yolo = YOLO(str(BASE_DIR / "leaf_segmentation_best.pt"))

with open(BASE_DIR / "class_names.json", "r", encoding="utf-8") as file:
    class_names = json.load(file)

if isinstance(class_names, dict):
    try:
        class_names = [class_names[str(i)] for i in range(len(class_names))]
    except KeyError:
        class_names = list(class_names.keys())

print("All Plant Doctor models are ready!")


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def readable_class_name(name):
    """Turn labels such as Tomato___Early_blight into easy-to-read text."""
    return str(name).replace("___", " | ").replace("_", " ")


def make_overlay(image_array, mask, threshold=0.5):
    """Show the U-Net mask over the uploaded image."""
    mask_image = Image.fromarray(
        (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    )
    mask_image = mask_image.resize(
        (image_array.shape[1], image_array.shape[0]),
        Image.Resampling.BILINEAR
    )
    mask_array = np.asarray(mask_image, dtype=np.float32) / 255.0
    affected = mask_array >= threshold

    overlay = image_array.astype(np.float32).copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 235
    overlay[affected] = (
        0.55 * overlay[affected] + 0.45 * red[affected]
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def analyze_leaf(image):
    if image is None:
        raise gr.Error("Please add a leaf photo first.")

    image = image.convert("RGB")
    original_array = np.asarray(image)

    # 1. MobileNetV2: predict the disease class.
    height, width = classifier.input_shape[1:3]
    classifier_image = ImageOps.fit(image, (width, height))
    classifier_input = np.asarray(
        classifier_image, dtype=np.float32
    )[None, ...]

    probabilities = classifier.predict(
        classifier_input, verbose=0
    )[0]

    top_indices = np.argsort(probabilities)[::-1][:5]
    top_predictions = [
        {
            "class": str(class_names[int(index)]),
            "readable": readable_class_name(class_names[int(index)]),
            "probability": float(probabilities[index]) * 100
        }
        for index in top_indices
    ]

    predicted = top_predictions[0]
    prediction_label = {
        item["readable"]: item["probability"] / 100
        for item in top_predictions
    }

    # 2. U-Net: estimate possible affected areas.
    height, width = unet.input_shape[1:3]
    unet_image = ImageOps.fit(image, (width, height))
    unet_input = np.asarray(unet_image, dtype=np.float32)[None, ...]

    mask = unet.predict(unet_input, verbose=0)[0, :, :, 0]
    mask_image = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
    overlay = make_overlay(np.asarray(unet_image), mask)

    # 3. YOLO: find the leaf area.
    yolo_result = yolo.predict(
        source=original_array,
        conf=0.25,
        verbose=False
    )[0]

    yolo_image = yolo_result.plot()
    # Ultralytics returns BGR. Gradio expects RGB.
    yolo_image = yolo_image[:, :, ::-1].copy()

    confidence = predicted["probability"]
    confidence_note = (
        "The AI is quite sure, but it can still be wrong."
        if confidence >= 80
        else "The AI is not sure. Try a clearer photo or ask a farming expert."
    )

    result_text = f"""
## Your result

**Most likely:** {predicted['readable']}

**AI score:** {confidence:.2f}%

{confidence_note}

## About the pictures

- **Problem area:** Red marks show spots that may be damaged. This is only a guess.
- **Leaf finder:** Shows where the AI found the leaf.
- **Note:** This app cannot tell how serious the disease is.
"""

    report_data = {
        "filename": "Uploaded leaf image",
        "predicted_class": predicted["readable"],
        "confidence": confidence,
        "top_predictions": top_predictions,
        "note": (
            "These results are AI guesses and can be wrong, including the "
            "marked pictures. This app cannot tell how serious a disease is."
        )
    }

    return (
        prediction_label,
        result_text,
        mask_image,
        overlay,
        yolo_image,
        report_data
    )


def create_pdf_report(report_data):
    if not report_data:
        raise gr.Error("Please check a leaf photo first, then create the report.")

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        )
    except ImportError:
        raise gr.Error(
            "To make PDF reports, please install ReportLab: "
            "python -m pip install reportlab"
        )

    green = colors.HexColor("#0D4A33")
    pale = colors.HexColor("#EFF6F1")
    line = colors.HexColor("#C9DCD0")
    created = datetime.now()
    output_path = Path(tempfile.mkdtemp()) / f"plant_report_{created:%Y%m%d_%H%M}.pdf"

    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5, leading=15)
    heading = ParagraphStyle(
        "Heading", parent=styles["Heading2"], textColor=green,
        fontSize=13, spaceBefore=16, spaceAfter=8
    )
    big = ParagraphStyle(
        "Big", parent=body, fontName="Helvetica-Bold", fontSize=18,
        leading=23, textColor=green
    )

    def page_frame(canvas, doc):
        width, height = A4
        canvas.saveState()
        canvas.setFillColor(green)
        canvas.rect(0, height - 30 * mm, width, 30 * mm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 20)
        canvas.drawString(18 * mm, height - 15 * mm, "Plant Doctor")
        canvas.setFont("Helvetica", 11)
        canvas.drawString(18 * mm, height - 22 * mm, "Leaf health report")
        canvas.drawRightString(width - 18 * mm, height - 22 * mm, f"{created:%d %B %Y, %I:%M %p}")
        canvas.setStrokeColor(line)
        canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
        canvas.setFillColor(colors.HexColor("#53665B"))
        canvas.setFont("Helvetica", 8.5)
        canvas.drawString(18 * mm, 10 * mm, "Student AI project. Not an expert diagnosis.")
        canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def box(rows, widths, extra):
        table = Table(rows, colWidths=widths, repeatRows=0)
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ] + extra))
        return table

    confidence = report_data["confidence"]
    certainty = "Quite sure" if confidence >= 80 else "Not sure"

    summary = box(
        [
            [Paragraph("Most likely result", body)],
            [Paragraph(report_data["predicted_class"], big)],
            [Paragraph(f"AI score: <b>{confidence:.2f}%</b> ({certainty})", body)],
        ],
        [174 * mm],
        [("BACKGROUND", (0, 0), (-1, -1), pale),
         ("LINEBEFORE", (0, 0), (0, -1), 4, green)],
    )

    rows = [["No.", "Plant and disease", "AI score"]]
    for number, item in enumerate(report_data["top_predictions"], start=1):
        rows.append([
            str(number),
            Paragraph(item["readable"], body),
            f"{item['probability']:.2f}%",
        ])
    results = box(rows, [16 * mm, 122 * mm, 36 * mm], [
        ("BACKGROUND", (0, 0), (-1, 0), green),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, line),
        ("ALIGN", (2, 0), (2, -1), "RIGHT"),
    ])

    story = [
        summary,
        Paragraph("Top possible results", heading),
        results,
        Paragraph("How the photo was checked", heading),
        Paragraph("<b>Disease guess:</b> compares your photo with 12 known disease types.", body),
        Paragraph("<b>Problem area:</b> marks spots that may be damaged.", body),
        Paragraph("<b>Leaf finder:</b> draws a line around the leaf.", body),
        Paragraph("What to do next", heading),
        Paragraph("1. Look at the plant and check other leaves for similar signs.", body),
        Paragraph("2. Take another clear photo in good light and check again.", body),
        Paragraph("3. Ask a farming expert before using any spray or treatment.", body),
        Paragraph("Please remember", heading),
        Paragraph(report_data["note"], body),
    ]

    document = SimpleDocTemplate(
        str(output_path), pagesize=A4, title="Plant Doctor leaf health report",
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=38 * mm, bottomMargin=22 * mm
    )
    document.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return str(output_path)


# ---------------------------------------------------------
# Interface styling
# ---------------------------------------------------------

custom_css = """
/* One dark palette for both system modes, so text stays readable. */
:root, .dark, .gradio-container {
    color-scheme: dark;
    --body-background-fill: #071a14;
    --background-fill-primary: #0f2a20;
    --background-fill-secondary: #143428;
    --block-background-fill: #0f2a20;
    --panel-background-fill: #0f2a20;
    --block-border-color: #2b5c47;
    --border-color-primary: #2b5c47;
    --body-text-color: #f1fbf5;
    --body-text-color-subdued: #bfdccb;
    --block-label-background-fill: #143428;
    --block-label-text-color: #f1fbf5;
    --block-title-text-color: #f1fbf5;
    --block-info-text-color: #bfdccb;
    --input-background-fill: #0a2018;
    --input-placeholder-color: #9fc2ae;
    --button-primary-background-fill: #c6f45d;
    --button-primary-background-fill-hover: #dcff8a;
    --button-primary-text-color: #10240a;
    --button-primary-text-color-hover: #10240a;
    --button-secondary-background-fill: #1d4636;
    --button-secondary-background-fill-hover: #275b46;
    --button-secondary-text-color: #f1fbf5;
    --table-even-background-fill: #0f2a20;
    --table-odd-background-fill: #143428;
    --table-text-color: #f1fbf5;
    --color-accent: #c6f45d;
    --color-accent-soft: #254d2c;
    --link-text-color: #c6f45d;
}

body, gradio-app, .gradio-container {
    background: #071a14 !important;
    color: var(--body-text-color);
}
.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 20px 16px 36px !important;
    font-family: 'Manrope', system-ui, sans-serif !important;
}

/* Hero: a leaf-shaped panel with faint veins. */
#pd-hero {
    background:
        repeating-linear-gradient(55deg, transparent 0 38px, rgba(198,244,93,.09) 38px 40px),
        linear-gradient(120deg, #0d3b2a, #17684a);
    border: 1px solid #3d7d5f;
    border-radius: 8px 64px;
    padding: 34px 36px;
    margin-bottom: 14px;
}
#pd-hero h1 {
    margin: 0 0 8px;
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 800;
    color: #ffffff !important;
}
#pd-hero p { margin: 0; font-size: 17px; color: #e6f8ec !important; }

.gradio-container h2, .gradio-container h3 { color: #dcff9a !important; }

.pd-card {
    background: #0f2a20 !important;
    border: 1px solid #2b5c47 !important;
    border-top: 3px solid #c6f45d !important;
    border-radius: 6px 22px;
    padding: 16px;
}
.pd-note {
    background: #1b3f2b;
    color: #f1fbf5;
    border-left: 4px solid #c6f45d;
    border-radius: 8px;
    padding: 13px 16px;
}

/* Tabs */
.gradio-container [role="tab"] { color: #cfe8d9 !important; font-weight: 700; }
.gradio-container [role="tab"][aria-selected="true"] { color: #c6f45d !important; }

button.primary { font-weight: 800 !important; border-radius: 999px !important; }
button:focus-visible { outline: 3px solid #ffffff !important; outline-offset: 2px; }

footer { display: none !important; }

@media (max-width: 700px) {
    #pd-hero { padding: 24px 20px; border-radius: 6px 36px; }
}
"""


# ---------------------------------------------------------
# Gradio app
# ---------------------------------------------------------

with gr.Blocks(
    title="Plant Doctor | Crop Leaf Analysis",
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="emerald",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Manrope"), "system-ui", "sans-serif"]
    ),
    css=custom_css,
    fill_width=True
) as demo:

    report_state = gr.State(None)

    gr.HTML("""
    <div id="pd-hero">
        <h1>🌿 Plant Doctor</h1>
        <p>Add a photo of a crop leaf and find out what may be wrong.</p>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("🏠 Home"):
            gr.Markdown("## Welcome to Plant Doctor")
            gr.Markdown(
                "Plant Doctor is a student AI project. It looks at a photo of a "
                "leaf and suggests which disease it may have."
            )

            with gr.Row():
                with gr.Column(elem_classes=["pd-card"]):
                    gr.Markdown("### 1. Add a photo")
                    gr.Markdown(
                        "Choose a clear photo taken in good light."
                    )
                with gr.Column(elem_classes=["pd-card"]):
                    gr.Markdown("### 2. Check the leaf")
                    gr.Markdown(
                        "Press one button and the AI looks at your photo."
                    )
                with gr.Column(elem_classes=["pd-card"]):
                    gr.Markdown("### 3. See your result")
                    gr.Markdown(
                        "See the likely disease, the score and the marked pictures."
                    )

            gr.Markdown("""
### What the app does

- **Guesses the disease** from your photo.
- **Marks problem spots** on the leaf.
- **Finds the leaf** in the picture.

<div class="pd-note">
<b>Remember:</b> This is an AI guess, not a sure answer.
The app knows only 12 disease types.
</div>
""")

        with gr.Tab("🔍 Check a Leaf"):
            gr.Markdown("## Check your leaf")
            gr.Markdown("Add your photo, then press **Check My Leaf**.")

            with gr.Row():
                input_image = gr.Image(
                    type="pil",
                    label="Your leaf photo",
                    height=330
                )
                with gr.Column():
                    gr.Markdown("### Tips for a good photo")
                    gr.Markdown(
                        "- Use JPG, JPEG or PNG.\n"
                        "- Keep the leaf clearly visible.\n"
                        "- Avoid very dark or blurry photos.\n"
                        "- Use one main leaf if possible."
                    )
                    analyze_button = gr.Button(
                        "🌱 Check My Leaf",
                        variant="primary",
                        size="lg"
                    )

            gr.Markdown("## Result")
            prediction_output = gr.Label(
                label="Top 5 possible results",
                num_top_classes=5
            )
            result_output = gr.Markdown(
                "Your result will show here."
            )

            gr.Markdown("## Pictures")
            with gr.Row():
                unet_mask_output = gr.Image(
                    label="Problem area (white parts)",
                    height=260
                )
                unet_overlay_output = gr.Image(
                    label="Problem area on the leaf (red)",
                    height=260
                )
                yolo_output = gr.Image(
                    label="Leaf found",
                    height=260
                )

            gr.Markdown("""
<div class="pd-note">
<b>What the pictures mean:</b><br>
White and red parts may be damaged. The boxed or outlined picture
shows the leaf the AI found. These marks can be wrong.
</div>
""")

            gr.Markdown("## Save your report")
            gr.Markdown(
                "Get a neat PDF of your result to save or share."
            )
            pdf_button = gr.Button("📄 Make PDF Report", variant="primary")
            pdf_output = gr.File(
                label="Download your report",
                interactive=False
            )

        with gr.Tab("📘 Help"):
            gr.Markdown("## How this app works")
            gr.Markdown(
                "Plant Doctor is a student project that uses AI to study leaf photos."
            )
            gr.Markdown("""
### The three AI tools

- **Disease guess (MobileNetV2):** picks the closest of 12 disease types.
- **Problem area (U-Net):** marks spots that may be damaged.
- **Leaf finder (YOLO):** finds and outlines the leaf.

### Good to know

- The app knows only 12 disease types.
- A high score does not mean the result is surely right.
- Photos from the field can be harder to read.
- The app cannot tell how serious a disease is.
""")

    analyze_button.click(
        fn=analyze_leaf,
        inputs=input_image,
        outputs=[
            prediction_output,
            result_output,
            unet_mask_output,
            unet_overlay_output,
            yolo_output,
            report_state
        ]
    )

    pdf_button.click(
        fn=create_pdf_report,
        inputs=report_state,
        outputs=pdf_output
    )


if __name__ == "__main__":
    demo.launch()