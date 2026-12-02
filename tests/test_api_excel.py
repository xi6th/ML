import io
import tempfile

import pytest
from fastapi import HTTPException
from openpyxl import Workbook
from starlette.datastructures import Headers, UploadFile

import api


@pytest.fixture(autouse=True)
def clear_api_state():
    api._state.clear()
    yield
    api._state.clear()


def _workbook_bytes():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["Region", "Revenue", "Orders"])
    sheet.append(["North", 100, 4])
    sheet.append(["South", 300, 6])
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


def _upload(filename, content, content_type):
    file_object = tempfile.SpooledTemporaryFile()
    file_object.write(content)
    file_object.seek(0)
    return UploadFile(
        file_object,
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def test_summarize_excel_includes_sheet_samples_and_numeric_statistics():
    context, sheet_names, truncated = api._summarize_excel(_workbook_bytes())

    assert sheet_names == ["Sales"]
    assert truncated is False
    assert "Columns: Region | Revenue | Orders" in context
    assert "Revenue: count=2, min=100, max=300, mean=200" in context
    assert "Region=North; Revenue=100; Orders=4" in context


def test_analyze_excel_endpoint(monkeypatch):
    captured = {}
    api._state["model"] = object()

    def fake_generate(messages, max_new_tokens):
        captured["messages"] = messages
        captured["max_new_tokens"] = max_new_tokens
        return "Revenue is higher in South."

    monkeypatch.setattr(api, "_generate_answer", fake_generate)
    upload = _upload(
        "sales.xlsx",
        _workbook_bytes(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    response = api.analyze_excel(
        file=upload,
        question="Which region has more revenue?",
        instructions=None,
        max_new_tokens=250,
    )

    assert response.question == "Which region has more revenue?"
    assert response.answer == "Revenue is higher in South."
    assert response.filename == "sales.xlsx"
    assert response.sheets_analyzed == ["Sales"]
    assert response.truncated is False
    assert "Region=South; Revenue=300; Orders=6" in captured["messages"][1]["content"]
    assert captured["max_new_tokens"] == 250


def test_analyze_excel_rejects_legacy_xls(monkeypatch):
    api._state["model"] = object()
    upload = _upload("sales.xls", b"not-an-xlsx", "application/vnd.ms-excel")

    with pytest.raises(HTTPException) as exc_info:
        api.analyze_excel(
            file=upload,
            question="Analyze it",
            instructions=None,
            max_new_tokens=300,
        )

    assert exc_info.value.status_code == 415
    assert ".xlsx" in exc_info.value.detail


def test_analyze_excel_rejects_invalid_workbook(monkeypatch):
    api._state["model"] = object()
    upload = _upload("sales.xlsx", b"not-an-xlsx", "application/octet-stream")

    with pytest.raises(HTTPException) as exc_info:
        api.analyze_excel(
            file=upload,
            question="Analyze it",
            instructions=None,
            max_new_tokens=300,
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == "file is not a valid Excel workbook"
