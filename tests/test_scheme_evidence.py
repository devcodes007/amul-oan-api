import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

import app.services.scheme_ingestion as si
from app.services.scheme_evidence import SchemeEvidenceArchive, SchemeEvidenceError


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "evidence"
    monkeypatch.setattr(si.settings, "scheme_evidence_dir", str(root))
    monkeypatch.setattr(si.settings, "scheme_content_filter_enabled", True)
    monkeypatch.setattr(si.settings, "scheme_content_filter_endpoint_url", "http://filter.test")
    monkeypatch.setattr(si.settings, "oss_inference_api_key", "test-key-not-to-be-archived")
    return SchemeEvidenceArchive(root)


@pytest.fixture
def pdf_pipeline(archive, monkeypatch):
    state = {"pdf": b"%PDF-preserved-version-1", "ocr_calls": 0, "filter_calls": 0}
    raw = "Eligibility: suppliers only.\nPage 1\nPrior approval is required."

    async def fetch(_client, _url):
        return state["pdf"]

    async def extract(_client, _pdf, *, ocr_stats=None):
        state["ocr_calls"] += 1
        ocr_stats.update(
            original_pages=2, total_pages=2, failed_pages=0, unrendered_pages=0,
            pages=[
                {"page": 1, "status": "succeeded", "text": "Eligibility: suppliers only.\nPage 1"},
                {"page": 2, "status": "succeeded", "text": "Prior approval is required."},
            ],
        )
        return raw

    def respond(_request):
        state["filter_calls"] += 1
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": raw.replace("Page 1\n", "")}}],
        })

    monkeypatch.setattr(si, "fetch_bytes", fetch)
    monkeypatch.setattr(si, "extract_text_from_pdf_bytes", extract)

    def build(prior=None, observed_at="first observation"):
        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                return await si._build_pdf_record(
                    client, si.BANAS_SOURCE, "Example", "https://test/source.pdf", observed_at,
                    prior_records_by_url={"https://test/source.pdf": prior} if prior else {},
                )
        return asyncio.run(run())

    return state, raw, build


def test_recover_record_and_raw_evidence_without_cache_or_network(archive, pdf_pipeline):
    state, raw, build = pdf_pipeline
    record = build()
    evidence = record["evidence"]
    assert record["evidence_status"] == "preserved"
    assert "raw_ocr" not in record
    assert archive.read(evidence["source"]) == state["pdf"]
    extracted = archive.read_json(evidence["extraction"])
    assert extracted["raw_ocr"] == raw
    assert extracted["stats"]["pages"][1]["page"] == 2
    assert extracted["ocr_config"]["model"] == "chandra"
    assert "Page 1" not in record["content"]

    # A new archive instance needs only a reference and the persisted directory.
    recovery_archive = SchemeEvidenceArchive(archive.root)
    snapshots = recovery_archive.list_snapshots(scheme_url="https://test/source.pdf")
    assert len(snapshots) == 1
    recovered = recovery_archive.recover(snapshots[0]["reference"])
    assert recovered == record
    snapshot = archive.read_json(evidence["snapshot"])
    assert snapshot["record"]["last_refreshed_at"] == "first observation"
    assert snapshot["record"]["scheme_url"] == "https://test/source.pdf"
    assert snapshot["processing"]["validation_version"] == si.SCHEME_CONTENT_FILTER_VALIDATION_VERSION
    assert "test-key-not-to-be-archived" not in json.dumps(snapshot)


def test_source_changes_preserve_recoverable_old_versions(archive, pdf_pipeline):
    state, _raw, build = pdf_pipeline
    first = build()
    original_pdf = state["pdf"]
    state["pdf"] = b"%PDF-preserved-version-2"
    second = build(first, "second observation")
    assert first["content_hash"] != second["content_hash"]
    assert archive.recover(first["evidence"]["snapshot"]) == first
    assert archive.recover(second["evidence"]["snapshot"]) == second
    assert archive.read(first["evidence"]["source"]) == original_pdf
    assert archive.read(second["evidence"]["source"]) == state["pdf"]


def test_archive_reuses_raw_ocr_after_filter_change(archive, pdf_pipeline, monkeypatch):
    state, raw, build = pdf_pipeline
    first = build()
    monkeypatch.setattr(si, "SCHEME_CONTENT_FILTER_VALIDATION_VERSION", 2)
    second = build(first, "second observation")
    assert state["ocr_calls"] == 1
    assert state["filter_calls"] == 2
    assert first["evidence"]["extraction"] == second["evidence"]["extraction"]
    assert first["evidence"]["snapshot"] != second["evidence"]["snapshot"]
    assert archive.read_json(second["evidence"]["extraction"])["raw_ocr"] == raw
    assert archive.recover(first["evidence"]["snapshot"]) == first


def test_current_cache_reuse_keeps_original_extraction_date(archive, pdf_pipeline):
    state, _raw, build = pdf_pipeline
    first = build()
    second = build(first, "second observation")
    assert state["ocr_calls"] == state["filter_calls"] == 1
    assert first["evidence"]["extraction"] == second["evidence"]["extraction"]
    assert archive.read_json(second["evidence"]["extraction"])["extracted_at"] == "first observation"
    assert second["last_refreshed_at"] == "second observation"


def test_cached_content_must_match_archived_snapshot(archive, pdf_pipeline):
    state, _raw, build = pdf_pipeline
    first = build()
    tampered = {**first, "content": "All applicants qualify."}
    second = build(tampered, "new observation")
    assert state["ocr_calls"] == 2
    assert second["content"] == first["content"]
    assert archive.recover(first["evidence"]["snapshot"]) == first


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_missing_or_corrupt_extraction_requires_fresh_ocr(archive, pdf_pipeline, damage):
    state, _raw, build = pdf_pipeline
    first = build()
    path = archive._path(first["evidence"]["extraction"])
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"corrupt evidence")
    second = build(first, "new observation")
    assert second["evidence_status"] == "preserved"
    assert state["ocr_calls"] == 2
    assert archive.recover(second["evidence"]["snapshot"]) == second


def test_old_cache_without_archive_is_reextracted_once(archive, pdf_pipeline):
    state, _raw, build = pdf_pipeline
    first = build()
    first.pop("evidence")
    first.pop("evidence_status")
    second = build(first, "archive enabled")
    third = build(second, "next refresh")
    assert state["ocr_calls"] == 2
    assert archive.recover(third["evidence"]["snapshot"]) == third


def test_changed_ocr_settings_do_not_reuse_old_extraction(archive, pdf_pipeline, monkeypatch):
    state, _raw, build = pdf_pipeline
    first = build()
    monkeypatch.setattr(si.settings, "scheme_pdf_render_dpi", 150)
    second = build(first, "new OCR settings")
    assert state["ocr_calls"] == 2
    assert first["evidence"]["extraction"] != second["evidence"]["extraction"]


def test_corrupted_source_cannot_be_reused_or_recovered(archive, pdf_pipeline):
    _state, _raw, build = pdf_pipeline
    first = build()
    archive._path(first["evidence"]["source"]).write_bytes(b"tampered")
    with pytest.raises(SchemeEvidenceError, match="checksum"):
        archive.recover(first["evidence"]["snapshot"])
    with pytest.raises(si.SchemeDependencyError, match="archive failed"):
        build(first)


def test_snapshot_failure_aborts_publication_but_preserves_source_and_raw(archive, pdf_pipeline, monkeypatch):
    _state, _raw, build = pdf_pipeline

    def fail(*_args, **_kwargs):
        raise SchemeEvidenceError("write failed")

    monkeypatch.setattr(SchemeEvidenceArchive, "snapshot", fail)
    with pytest.raises(si.SchemeDependencyError, match="refresh aborted"):
        build()
    assert len(list((archive.root / "pdf").glob("*.pdf"))) == 1
    assert len(list((archive.root / "extraction").glob("*.json"))) == 1
    assert not (archive.root / "snapshot").exists()


def test_atomic_write_failure_does_not_publish_partial_objects(archive, monkeypatch):
    def fail(*_args):
        raise OSError("disk unavailable")

    monkeypatch.setattr("app.services.scheme_evidence.os.replace", fail)
    with pytest.raises(SchemeEvidenceError, match="Cannot preserve"):
        archive.put("pdf", b"original")
    assert list((archive.root / "pdf").iterdir()) == []


@pytest.mark.parametrize("reference", [
    {"kind": "../outside", "sha256": "a" * 64},
    {"kind": "pdf", "sha256": "../outside"},
    {"kind": [], "sha256": "a" * 64},
    None,
])
def test_archive_rejects_invalid_references(archive, reference):
    with pytest.raises(SchemeEvidenceError, match="Invalid evidence reference"):
        archive.read(reference)


def test_html_snapshot_preserves_source_and_heading(archive, monkeypatch):
    html = (
        '<div class="wpb_text_column"><div class="wpb_wrapper">'
        '<p><strong>Scheme No. 1: Accident cover</strong></p>'
        '<p>Registered suppliers only.</p></div></div>'
    )

    async def fetch(*_args):
        return html

    monkeypatch.setattr(si, "fetch_html", fetch)
    records = asyncio.run(si._ingest_sarhad_source(si.SARHAD_SOURCE, SimpleNamespace()))
    assert len(records) == 1
    record = records[0]
    assert archive.read(record["evidence"]["source"]).decode("utf-8") == html
    extraction = archive.read_json(record["evidence"]["extraction"])
    assert extraction["heading"] == record["scheme_title"] == "Accident cover"
    assert archive.recover(record["evidence"]["snapshot"]) == record


def test_page_audit_records_failures_and_unrendered_positions(archive, monkeypatch):
    monkeypatch.setattr(si.settings, "scheme_ocr_endpoint_url", "http://ocr.test")
    monkeypatch.setattr(si, "SCHEME_PDF_MAX_RENDER_PAGES", 3)
    monkeypatch.setattr(si, "SCHEME_OCR_MAX_FAILED_PAGE_RATIO", 1)

    def render(*_args, render_stats=None, **_kwargs):
        render_stats["original_pages"] = 4
        return ["a", "b", "c"]

    async def ocr(*_args, **_kwargs):
        return [{"markdown": "Valid rule", "error": False}, None,
                {"markdown": "Truncated text", "error": True}]

    monkeypatch.setattr(si, "render_pdf_to_base64_images", render)
    monkeypatch.setattr(si, "_ocr_pages_concurrent", ocr)
    stats = {}
    raw = asyncio.run(si.extract_text_from_pdf_bytes(SimpleNamespace(), b"pdf", ocr_stats=stats))
    assert raw == "Valid rule"
    assert [(p["page"], p["status"]) for p in stats["pages"]] == [
        (1, "succeeded"), (2, "failed"), (3, "failed"), (4, "not_rendered"),
    ]
    assert stats["pages"][2]["text"] == "Truncated text"


def test_failed_ocr_preserves_source_and_failure_details(archive, monkeypatch):
    async def fetch(*_args):
        return b"original failed PDF"

    async def extract(*_args, ocr_stats=None):
        ocr_stats.update(
            original_pages=1, total_pages=1, failed_pages=1, unrendered_pages=0,
            pages=[{"page": 1, "status": "failed", "text": ""}], raw_ocr="",
        )
        raise si.SchemeParseError("OCR failed")

    monkeypatch.setattr(si, "fetch_bytes", fetch)
    monkeypatch.setattr(si, "extract_text_from_pdf_bytes", extract)
    record = asyncio.run(si._build_pdf_record(
        SimpleNamespace(), si.BANAS_SOURCE, "Failure", "https://test/failure.pdf", "now",
    ))
    assert record is None
    assert len(list((archive.root / "pdf").glob("*.pdf"))) == 1
    failures = list((archive.root / "extraction").glob("*.json"))
    assert len(failures) == 1
    failed = archive.read_json({"kind": "extraction", "sha256": failures[0].stem})
    assert failed["status"] == "failed"
    assert failed["stats"]["pages"][0]["status"] == "failed"
    assert archive.list_snapshots() == []


def test_disabled_archive_is_explicit_and_creates_no_files(archive, pdf_pipeline, monkeypatch):
    _state, _raw, build = pdf_pipeline
    monkeypatch.setattr(si.settings, "scheme_evidence_dir", None)
    record = build()
    assert record["evidence_status"] == "not_configured"
    assert record["evidence"] is None
    assert not archive.root.exists()
