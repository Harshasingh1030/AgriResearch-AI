import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

@pytest.fixture
def pdf(tmp_path, request):
    root = tmp_path / "knowledge_base"
    root.mkdir()
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Synthetic retrieval fixture"})
    for text in getattr(request, "param", ["Test inventory: violin strings and musical instruments.",
                 "Test plot Delta: drip irrigation pipes deliver water to rice plants."]):
        page = writer.add_blank_page(600, 800)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    path = root / "sample.pdf"
    writer.write(path)
    return path



