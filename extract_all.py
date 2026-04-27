import os
import glob
import sys

# Force stdout to UTF-8
sys.stdout.reconfigure(encoding='utf-8')

folder = r"e:\作品集\Car anasys"
files = sorted([f for f in glob.glob(os.path.join(folder, "*")) if os.path.isfile(f) and not os.path.basename(f).startswith('extract') and not os.path.basename(f).endswith('.py') and not os.path.basename(f).endswith('.md')])

out_path = os.path.join(folder, "extracted_utf8.txt")

with open(out_path, "w", encoding="utf-8") as out:
    for f in files:
        out.write(f"\n{'='*60}\n")
        out.write(f"FILE: {os.path.basename(f)}\n")
        out.write('='*60 + "\n")
        ext = os.path.splitext(f)[1].lower()
        try:
            if ext == '.xlsx':
                import pandas as pd
                xl = pd.ExcelFile(f)
                out.write(f"Sheets: {xl.sheet_names}\n")
                for sheet in xl.sheet_names:
                    out.write(f"\n--- Sheet: {sheet} ---\n")
                    df = xl.parse(sheet)
                    out.write(df.head(30).to_string(index=False))
                    out.write(f"\n... ({len(df)} rows total)\n")
            elif ext in ('.pptx',):
                from pptx import Presentation
                prs = Presentation(f)
                for i, slide in enumerate(prs.slides, 1):
                    out.write(f"\n--- Slide {i} ---\n")
                    texts = []
                    for shape in slide.shapes:
                        if hasattr(shape, "text") and shape.text.strip():
                            texts.append(shape.text.strip())
                    out.write("\n".join(texts) + "\n")
            elif ext == '.ppt':
                out.write("[.ppt format - old binary format, python-pptx cannot read directly]\n")
                # Try libreoffice conversion
                try:
                    import subprocess
                    temp_dir = os.path.join(folder, "_temp_ppt")
                    os.makedirs(temp_dir, exist_ok=True)
                    base = os.path.splitext(os.path.basename(f))[0]
                    result = subprocess.run(
                        ["soffice", "--headless", "--convert-to", "pptx", "--outdir", temp_dir, f],
                        capture_output=True, text=True, timeout=60
                    )
                    converted = os.path.join(temp_dir, base + ".pptx")
                    if os.path.exists(converted):
                        from pptx import Presentation
                        prs = Presentation(converted)
                        for i, slide in enumerate(prs.slides, 1):
                            out.write(f"\n--- Slide {i} ---\n")
                            texts = []
                            for shape in slide.shapes:
                                if hasattr(shape, "text") and shape.text.strip():
                                    texts.append(shape.text.strip())
                            out.write("\n".join(texts) + "\n")
                    else:
                        out.write("LibreOffice conversion failed or not available.\n")
                        out.write(f"stderr: {result.stderr}\n")
                except Exception as e:
                    out.write(f"Conversion error: {e}\n")
            elif ext == '.pdf':
                text_extracted = False
                try:
                    import pdfplumber
                    with pdfplumber.open(f) as pdf:
                        out.write(f"Pages: {len(pdf.pages)}\n")
                        for i, page in enumerate(pdf.pages, 1):
                            out.write(f"\n--- Page {i} ---\n")
                            text = page.extract_text()
                            if text:
                                out.write(text[:2000])
                                if len(text) > 2000:
                                    out.write("\n...")
                                out.write("\n")
                            else:
                                out.write("[No text extracted]\n")
                    text_extracted = True
                except Exception as e:
                    out.write(f"pdfplumber error: {e}\n")
                if not text_extracted:
                    try:
                        import PyPDF2
                        reader = PyPDF2.PdfReader(f)
                        out.write(f"Pages: {len(reader.pages)}\n")
                        for i, page in enumerate(reader.pages, 1):
                            out.write(f"\n--- Page {i} ---\n")
                            text = page.extract_text()
                            if text:
                                out.write(text[:2000])
                                if len(text) > 2000:
                                    out.write("\n...")
                                out.write("\n")
                    except Exception as e2:
                        out.write(f"PyPDF2 error: {e2}\n")
            else:
                out.write(f"Unknown extension: {ext}\n")
        except Exception as e:
            out.write(f"ERROR: {e}\n")

print(f"Extraction complete. Output: {out_path}")
