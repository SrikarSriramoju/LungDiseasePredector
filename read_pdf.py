from pypdf import PdfReader

reader = PdfReader("3. Chest X Ray ASSIGNMENT.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()

with open("assignment_text.txt", "w", encoding="utf-8") as f:
    f.write(text)
