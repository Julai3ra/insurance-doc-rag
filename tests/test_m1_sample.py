import json
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from src.ingest import InsurancePDFParser


def create_sample_policy_pdf(output_path: Path):
    doc = SimpleDocTemplate(str(output_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Apex Health Shield Policy - Base Document", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Section 1.1 Deductible and Waiting Period", styles["Heading2"]))
    story.append(Paragraph(
        "The annual deductible under this policy is Rs. 15,000 per insured person. "
        "A general waiting period of 30 days applies from the policy inception date.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 12))

    # Coverage Matrix Table (R-07 test readiness)
    story.append(Paragraph("Schedule A Coverage Limits", styles["Heading2"]))
    table_data = [
        ["Benefit", "Sub-Limit", "Co-Pay"],
        ["Room Rent", "Rs. 5,000 / day", "0%"],
        ["Cataract Surgery", "Rs. 40,000 / eye", "10%"],
        ["Ambulance", "Rs. 3,000 / claim", "0%"],
    ]
    t = Table(table_data)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Clause 4.2 Base Exclusions", styles["Heading2"]))
    story.append(Paragraph("- Cosmetic surgery and dental treatments unless accidental.", styles["Normal"]))
    story.append(Paragraph("- Pre-existing diseases (PED) excluded for 36 months.", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Endorsement E-01 PED Waiting Period Override", styles["Heading2"]))
    story.append(Paragraph(
        "Effective 2026-04-01, this endorsement modifies Clause 4.2. "
        "The waiting period for pre-existing diseases (PED) is reduced from 36 months to 24 months.",
        styles["Normal"]
    ))

    doc.build(story)


if __name__ == "__main__":
    sample_pdf = Path("data/raw/apex_policy_v1.pdf")
    sample_pdf.parent.mkdir(parents=True, exist_ok=True)
    create_sample_policy_pdf(sample_pdf)

    parser = InsurancePDFParser(str(sample_pdf), doc_id="apex_v1", effective_date="2026-04-01")
    chunks = parser.parse()

    out_file = Path("data/processed/apex_v1_chunks.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.to_json() + "\n")

    print(f"Parsed {len(chunks)} chunks into {out_file}")
    for c in chunks:
        print(f"  [{c.chunk_id}] ({c.chunk_type}) | {c.section_or_clause} | hash={c.sha256_hash[:8]}...")