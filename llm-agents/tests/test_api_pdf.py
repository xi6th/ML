import io
import tempfile

import pytest
from fastapi import HTTPException
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, StreamObject
from starlette.datastructures import Headers, UploadFile

import api


@pytest.fixture(autouse=True)
def clear_api_state():
    api._state.clear()
    yield
    api._state.clear()


def _pdf_bytes(text="Quarterly revenue increased by 25 percent.", password=None):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): font_reference}
            )
        }
    )
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = StreamObject()
    content.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(content)
    if password:
        writer.encrypt(password)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _upload(filename, content, content_type="application/pdf"):
    file_object = tempfile.SpooledTemporaryFile()
    file_object.write(content)
    file_object.seek(0)
    return UploadFile(
        file_object,
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def test_summarize_pdf_extracts_page_labelled_text():
    context, pages_analyzed, total_pages, truncated = api._summarize_pdf(_pdf_bytes())

    assert "Page 1:" in context
    assert "Quarterly revenue increased by 25 percent." in context
    assert pages_analyzed == 1
    assert total_pages == 1
    assert truncated is False


def test_analyze_pdf_endpoint(monkeypatch):
    captured = {}
    api._state["model"] = object()

    def fake_generate(messages, max_new_tokens):
        captured["messages"] = messages
        captured["max_new_tokens"] = max_new_tokens
        return "Revenue increased by 25 percent."

    monkeypatch.setattr(api, "_generate_answer", fake_generate)
    response = api.analyze_pdf(
        file=_upload("report.pdf", _pdf_bytes()),
        question="What changed?",
        instructions=None,
        max_new_tokens=250,
    )

    assert response.question == "What changed?"
    assert response.answer == "Revenue increased by 25 percent."
    assert response.filename == "report.pdf"
    assert response.pages_analyzed == 1
    assert response.total_pages == 1
    assert response.truncated is False
    assert "Quarterly revenue increased" in captured["messages"][1]["content"]
    assert captured["max_new_tokens"] == 250


def test_analyze_pdf_rejects_password_protected_file():
    api._state["model"] = object()

    with pytest.raises(HTTPException) as exc_info:
        api.analyze_pdf(
            file=_upload("protected.pdf", _pdf_bytes(password="secret")),
            question="Analyze it",
            instructions=None,
            max_new_tokens=300,
        )

    assert exc_info.value.status_code == 422
    assert "password-protected" in exc_info.value.detail


def test_analyze_pdf_rejects_image_only_file():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    output = io.BytesIO()
    writer.write(output)
    api._state["model"] = object()

    with pytest.raises(HTTPException) as exc_info:
        api.analyze_pdf(
            file=_upload("scan.pdf", output.getvalue()),
            question="Analyze it",
            instructions=None,
            max_new_tokens=300,
        )

    assert exc_info.value.status_code == 422
    assert "require OCR" in exc_info.value.detail
