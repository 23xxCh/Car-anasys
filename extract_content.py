import os
import glob

folder = r"e:\作品集\Car anasys"
files = sorted(glob.glob(os.path.join(folder, "*")))

for f in files:
    print(f"\n{'='*60}")
    print(f"FILE: {os.path.basename(f)}")
    print('='*60)
    ext = os.path.splitext(f)[1].lower()
    try:
        if ext == '.xlsx':
            import pandas as pd
            xl = pd.ExcelFile(f)
            print(f"Sheets: {xl.sheet_names}")
            for sheet in xl.sheet_names:
                print(f"\n--- Sheet: {sheet} ---")
                df = xl.parse(sheet)
                print(df.head(20).to_string(index=False))
                if len(df) > 20:
                    print(f"... ({len(df)} rows total)")
        elif ext in ('.pptx',):
            from pptx import Presentation
            prs = Presentation(f)
            for i, slide in enumerate(prs.slides, 1):
                print(f"\n--- Slide {i} ---")
                texts = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        texts.append(shape.text.strip())
                print("\n".join(texts))
        elif ext == '.ppt':
            print("[.ppt format - trying to read with pptx lib, may fail]")
            try:
                from pptx import Presentation
                prs = Presentation(f)
                for i, slide in enumerate(prs.slides, 1):
                    print(f"\n--- Slide {i} ---")
                    texts = []
                    for shape in slide.shapes:
                        if hasattr(shape, "text") and shape.text.strip():
                            texts.append(shape.text.strip())
                    print("\n".join(texts))
            except Exception as e:
                print(f"Error reading .ppt: {e}")
        elif ext == '.pdf':
            import PyPDF2
            reader = PyPDF2.PdfReader(f)
            print(f"Pages: {len(reader.pages)}")
            for i, page in enumerate(reader.pages, 1):
                print(f"\n--- Page {i} ---")
                text = page.extract_text()
                if text:
                    print(text[:1500])
                    if len(text) > 1500:
                        print("...")
        else:
            print(f"Unknown extension: {ext}")
    except Exception as e:
        print(f"ERROR: {e}")
