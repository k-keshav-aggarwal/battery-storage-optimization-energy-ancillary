import zipfile
import xml.etree.ElementTree as ET
import os

def read_docx(path):
    print(f"=== {path} ===")
    if not os.path.exists(path):
        print("File does not exist")
        return
    with zipfile.ZipFile(path) as z:
        xml_content = z.read("word/document.xml")
    root = ET.fromstring(xml_content)
    # The XML namespace for WordprocessingML
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    paragraphs = []
    for p in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
        texts = [node.text for node in p.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t') if node.text]
        if texts:
            paragraphs.append("".join(texts))
    full_text = "\n".join(paragraphs)
    out_name = os.path.splitext(os.path.basename(path))[0] + ".txt"
    with open(os.path.join("scratch", out_name), "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"Extracted {len(paragraphs)} paragraphs to scratch/{out_name}")
    print(f"First 500 chars:\n{full_text[:500]}\n")

read_docx("Paper_Review_and_Recommendations.docx")
read_docx("Reviewer_desk.docx")
