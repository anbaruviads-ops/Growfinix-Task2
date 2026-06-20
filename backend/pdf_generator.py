from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet

def create_pdf(text,prediction,confidence):

    filename = "report.pdf"

    doc = SimpleDocTemplate(filename)

    styles = getSampleStyleSheet()

    content = [

        Paragraph(
            "Fake News Detection Report",
            styles["Title"]
        ),

        Spacer(1,20),

        Paragraph(
            f"Prediction: {prediction}",
            styles["Heading2"]
        ),

        Paragraph(
            f"Confidence: {confidence}%",
            styles["Heading2"]
        ),

        Spacer(1,20),

        Paragraph(text,styles["BodyText"])
    ]

    doc.build(content)

    return filename