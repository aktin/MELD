# Requirement IDs refer to the DELAY-ED / MELT 24-hour test specification.
# Comments identify implemented sender responsibilities. Importer revision
# semantics (OQ-01/TC-UPD-001) and duplicate handling (TC-IDEMP-001) still
# require live DWH verification.

import glob
import hashlib
import json
import logging
import signal
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from threading import Event, Lock
from uuid import NAMESPACE_URL, uuid4, uuid5

import pandas as pd
from apscheduler.events import EVENT_JOB_MISSED
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent / "csv2cda-transformer" / "src"))
import interface
from transformer import transform


logger = logging.getLogger(__name__)
base_path = Path(__file__).resolve().parent
stop_requested = Event()
transmission_log_lock = Lock()
# Policy choice: three total attempts, with 1s and 2s backoff before retries.
MAX_SEND_ATTEMPTS = 3
TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}

def parse_test_window(t0: str, t1: str | None = None) -> tuple[datetime, datetime]:
    # Section 4.3 / NFR-008: require explicit offsets and measure 24 real hours in UTC.
    start = datetime.fromisoformat(t0)
    end = datetime.fromisoformat(t1) if t1 else None
    if start.utcoffset() is None or (end is not None and end.utcoffset() is None):
        raise ValueError("T0 and T1 must include a timezone offset")
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc) if end else start + timedelta(hours=24)
    if end - start != timedelta(hours=24):
        raise ValueError("T1 must be exactly 24 hours after T0")
    return start, end

column_map = {
    "hospital_id": "organisation_id",
    "a_encounter_num": "dokument_id",
    "patient_num": "patientennummer",
    "triage": "triage_stufe",
    "triagesystem": "triage_system",
    "aufnahme_ts": "aufnahme_zeitpunkt",
    "entlassung_ts": "entlassung_zeitpunkt",
    "triage_ts": "triage_zeitpunkt",
    "start_arztkontakt_ts": "arztkontakt_beginn_zeitpunkt",
    "update_ts": "dokument_erstellungszeitpunkt",
    "birth_date": "patient_geburtsdatum",
    "therapy_start_ts": "therapiebeginn_zeitpunkt",
    "therapy_end_ts": "therapieende_zeitpunkt",
    "end_arztkontakt_ts": "arztkontakt_ende_zeitpunkt",
    "patient_first_name": "patient_vorname",
    "patient_last_name": "patient_nachname",
    "insurance_name": "krankenkasse_name",
    "transport_method": "transportmittel",
}

scheduler = BackgroundScheduler(
            jobstores={
                "default": SQLAlchemyJobStore(
                    url=f"sqlite:///{base_path / 'cda_jobs.db'}"
                )
            },
            # REP-FR-001: a single worker keeps later updates behind inline retries.
            executors={"default": ThreadPoolExecutor(1)},
        )

def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("update_ts").rename(columns=column_map)
    df["triage_stufe"] = df["triage_stufe"].replace(
        {"red": "1", "orange": "2", "yellow": "3", "green": "4", "blue": "5"}
    )
    return df

def split_rows(df: pd.DataFrame) -> list[pd.DataFrame]:
    return [df.iloc[[i]].copy() for i in range(len(df))]

def save_rows(dfs: list[pd.DataFrame], path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for i, df in enumerate(dfs):
        df.to_csv(path / f"{i:04}.csv", sep=";", index=False)

def transform_snapshot(fields):
    tree = transform(fields)
    for node in tree.xpath(
        "//c:birthTime[@value=''] | //c:low[@value=''] | //c:high[@value='']",
        namespaces={"c": "urn:hl7-org:v3"},
    ):
        del node.attrib["value"]
        node.set("nullFlavor", "UNK")
    return tree

# Adapt incomplete visit snapshots without changing the transformer dependency.
interface.transform = transform_snapshot

def load_snapshot(path: Path) -> tuple[dict, dict]:
    row, = interface._read_csv(str(path))
    # CDA-FR-004: snapshot contents determine the document ID, independent of filename.
    document_id = str(uuid5(NAMESPACE_URL, "urn:meld:dry-run:" + json.dumps(row, sort_keys=True)))
    row["cda_dokument_id"] = document_id
    scheduled = pd.to_datetime(row["dokument_erstellungszeitpunkt"]).to_pydatetime().astimezone()
    return row, {
        "snapshot_id": path.stem,
        "csv_path": str(path.resolve()),
        "document_id": document_id,
        "hospital_id": row.get("organisation_id", ""),
        "encounter_id": row["dokument_id"],
        "patient_id": row.get("patientennummer", ""),
        "scheduled_ts": scheduled.isoformat(),
    }

def snapshot_args(path: Path, t0: datetime | None = None, t1: datetime | None = None) -> Namespace:
    return Namespace(
        csv=str(path.resolve()),
        t0=t0,
        t1=t1,
        case=None,
        dwh_url="http://localhost:8080/aktin/cda/fhir/Binary/",
        org_id="1.2.276.0.76.4.17.9999",
        org_name="Unbekannte Organisation",
        author_prefix="",
        author_first="Max",
        author_last="Mustermann",
        log_cda="",
        log_file=str(path.parent / "send.log"),
    )

def archive_cda(args: Namespace, row: dict) -> tuple[Path, bytes]:
    # CDA-FR-001 / REP-FR-003: archive once and reuse the exact XML bytes on retry.
    archive_path = Path(args.csv).parent / "cda" / f"{row['cda_dokument_id']}.xml"
    if archive_path.exists():
        return archive_path, archive_path.read_bytes()
    tree, _ = interface._build_cda(
        row, args.org_id, args.org_name,
        args.author_prefix, args.author_first, args.author_last,
    )
    xml_bytes = etree.tostring(
        tree.getroot(), xml_declaration=True, encoding="UTF-8", pretty_print=False
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = archive_path.with_suffix(".tmp")
    temporary_path.write_bytes(xml_bytes)
    temporary_path.replace(archive_path)
    return archive_path, xml_bytes

def prepare_cdas(path: Path) -> dict:
    # Section 11.1 step 5: prepare every staged snapshot, including completed rows.
    file_paths = sorted(path.glob("*.csv"))
    if not file_paths:
        raise ValueError("No snapshot CSVs found")
    manifest_path = path / "cda" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "preparing", "expected_count": len(file_paths), "documents": {}}
    # Invalidate any earlier pass before rebuilding the validation evidence.
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    document_ids = set()
    failed = 0
    # Section 11.1 step 5: report preparation progress in the console and file log.
    logger.info("Preparing %s CDAs (build, validate, archive)", len(file_paths))
    for completed, file_path in enumerate(file_paths, start=1):
        if stop_requested.is_set():
            break
        record = {"csv_path": str(file_path.resolve()), "status": "failed"}
        try:
            row, metadata = load_snapshot(file_path)
            record.update(metadata)
            if record["document_id"] in document_ids:
                raise ValueError("Duplicate CDA document ID")
            document_ids.add(record["document_id"])
            args = snapshot_args(file_path)
            archive_path, xml_bytes = archive_cda(args, row)
            record.update(cda_path=str(archive_path.resolve()), cda_sha256=hashlib.sha256(xml_bytes).hexdigest())
            document = etree.fromstring(xml_bytes)
            # CDA-FR-003/004: verify archived document, patient and encounter identities.
            for query, expected in (
                ("/c:ClinicalDocument/c:id/@extension", record["document_id"]),
                ("/c:ClinicalDocument/c:recordTarget/c:patientRole/c:id/@extension", record["patient_id"]),
                ("/c:ClinicalDocument/c:componentOf/c:encompassingEncounter/c:id/@extension", record["encounter_id"]),
            ):
                if document.xpath(query, namespaces={"c": "urn:hl7-org:v3"}) != [expected]:
                    raise ValueError("Archived CDA identity does not match its snapshot")
            # CDA-FR-002: $validate performs XSD/Schematron checks without importing.
            validation_url = args.dwh_url.rstrip("/") + "/$validate"
            record["validation_url"] = validation_url
            status, body = interface._http_post(validation_url, xml_bytes, content_type="text/xml")
            record.update(validation_http_status=status, validation_response=body)
            if status != 200:
                raise ValueError(f"CDA validation returned HTTP {status}")
            # HTTP 200 can contain validation errors; inspect the FHIR issues as well.
            outcome = etree.fromstring(body.encode("utf-8"))
            if outcome.tag != "{http://hl7.org/fhir}OperationOutcome":
                raise ValueError("Expected a FHIR OperationOutcome from CDA validation")
            record["issues"] = []
            # CDA-FR-002: the live AKTIN validator emits unqualified issue children.
            for issue in outcome.xpath("./*[local-name()='issue']"):
                severities = issue.xpath("./*[local-name()='severity']/@value")
                record["issues"].append({
                    "severity": severities[0] if len(severities) == 1 else None,
                    "message": etree.tostring(issue, encoding="unicode"),
                })
            # Preserve warnings in the report for review, as required by CDA-FR-002.
            if any(issue["severity"] not in {"information", "warning"} for issue in record["issues"]):
                raise ValueError("CDA schema or semantic validation failed")
            record["status"] = "passed"
        except Exception as exc:
            record["error"] = str(exc)
            logger.exception("Failed to prepare %s", file_path)
        manifest["documents"][file_path.name] = record
        failed += record["status"] != "passed"
        if completed == 1 or completed % 100 == 0 or completed == len(file_paths):
            logger.info(
                "CDA preparation: %s/%s (%.1f%%); %s passed, %s failed",
                completed, len(file_paths), completed * 100 / len(file_paths), completed - failed, failed,
            )
    manifest["prepared_ts"] = datetime.now().astimezone().isoformat()
    manifest["status"] = "passed" if (
        not stop_requested.is_set()
        and len(manifest["documents"]) == len(file_paths)
        and all(record["status"] == "passed" for record in manifest["documents"].values())
    ) else "failed"
    temporary_path = manifest_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(manifest_path)
    logger.info(
        "CDA preparation %s: %s/%s processed; %s passed, %s failed; manifest: %s",
        manifest["status"], len(manifest["documents"]), len(file_paths),
        len(manifest["documents"]) - failed, failed, manifest_path,
    )
    if manifest["status"] != "passed":
        raise ValueError(f"CDA preparation failed; see {manifest_path}")
    return manifest

def log_transmission(path: Path, record: dict) -> None:
    # REP-FR-002: append structured attempt/outcome evidence; DWH import is separate.
    record = {**record, "logged_ts": datetime.now().astimezone().isoformat()}
    with transmission_log_lock:
        with (path.parent / "transmissions.jsonl").open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")

def log_missed_job(event, t0: datetime, t1: datetime) -> None:
    path = Path(event.job_id)
    _, record = load_snapshot(path)
    record.update(status="missed", reason_code="MISFIRE", scheduled_ts=event.scheduled_run_time.isoformat())
    # REP-FR-002 / REC-FR-001: distinguish this run's misses from older replay logs.
    record.update(t0=t0.astimezone(timezone.utc).isoformat(), t1=t1.astimezone(timezone.utc).isoformat())
    log_transmission(path, record)

def send_job(args: Namespace) -> None:
    path = Path(args.csv)
    completed = path.with_suffix(".done")
    if completed.exists():
        return
    record = {
        "csv_path": str(path.resolve()),
        "snapshot_id": path.stem,
        "attempt_id": str(uuid4()),
        "status": "failed",
        "http_status": None,
        "http_attempted": False,
    }
    try:
        # Preserve the run window even if reading the snapshot fails.
        record.update(t0=args.t0.astimezone(timezone.utc).isoformat(), t1=args.t1.astimezone(timezone.utc).isoformat())
        _, metadata = load_snapshot(path)
        record.update(metadata)
        if stop_requested.is_set():
            record.update(status="interrupted", reason_code="SHUTDOWN")
            return
        # Section 4.3: update_ts is the wall-clock schedule and must lie in [T0, T1).
        if not args.t0 <= datetime.fromisoformat(record["scheduled_ts"]) < args.t1:
            record.update(status="missed", reason_code="OUTSIDE_TEST_WINDOW")
            return

        # Replay uses only the validated archive and rejects changes after preparation.
        archive_path = path.parent / "cda" / f"{record['document_id']}.xml"
        manifest = json.loads((archive_path.parent / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "passed":
            raise ValueError("CDA preparation has not passed")
        prepared = manifest["documents"][path.name]
        if prepared["document_id"] != record["document_id"]:
            raise ValueError("Snapshot has changed since preparation")
        xml_bytes = archive_path.read_bytes()
        if prepared["cda_sha256"] != hashlib.sha256(xml_bytes).hexdigest():
            raise ValueError("CDA has changed since preparation")

        record.update(
            cda_path=str(archive_path.resolve()),
            cda_sha256=hashlib.sha256(xml_bytes).hexdigest(),
        )
        snapshot_record = record.copy()
        # REP-FR-001/003: finish retries here, using the bytes loaded above, before
        # the single worker can send a newer snapshot for this encounter.
        for attempt in range(1, MAX_SEND_ATTEMPTS + 1):
            # REP-FR-002: distinguish each attempt while keeping the snapshot identity.
            record = {**snapshot_record, "attempt_id": str(uuid4()), "attempt_number": attempt}
            if stop_requested.is_set():
                record.update(status="interrupted", reason_code="SHUTDOWN")
                break
            started = datetime.now(timezone.utc)
            # Section 4.3 / Section 11.2 step 11: check every attempt, including retries.
            if not args.t0 <= started < args.t1:
                record.update(status="interrupted", reason_code="BEFORE_T0" if started < args.t0 else "TEST_WINDOW_ENDED")
                break
            log_transmission(path, {**record, "status": "started"})
            # Recheck after writing the audit record so log I/O cannot push a POST past T1.
            started = datetime.now(timezone.utc)
            if not args.t0 <= started < args.t1:
                record.update(status="interrupted", reason_code="BEFORE_T0" if started < args.t0 else "TEST_WINDOW_ENDED")
                break
            delay = (started - datetime.fromisoformat(record["scheduled_ts"])).total_seconds()
            # NFR-003: report both accuracy limits; late recovery sends stay observable.
            record.update(
                send_started_ts=started.isoformat(),
                dispatch_delay_seconds=delay,
                timing_5s_exceeded=abs(delay) > 5,
                timing_30s_exceeded=abs(delay) > 30,
                http_attempted=True,
            )
            try:
                status, body = interface._http_post(args.dwh_url, xml_bytes, content_type="text/xml")
            except OSError as exc:
                record.update(reason_code="TRANSPORT_ERROR", error=str(exc))
                logger.warning("Failed to send %s: %s", args.csv, exc)
            else:
                record.update(http_status=status, response_body=body)
                if args.log_file:
                    interface._write_log(args.log_file, record["encounter_id"], status, xml_bytes, body)
                if status in (200, 201):
                    record["status"] = "success"
                    logger.info("Sent %s: HTTP %s", args.csv, status)
                else:
                    record["reason_code"] = "HTTP_ERROR"
                    logger.error("Failed to send %s: HTTP %s", args.csv, status)
            if record["timing_5s_exceeded"]:
                logger.warning("NFR-003: dispatch of %s deviates %.3f seconds from schedule", args.csv, delay)
            transient = record.get("reason_code") == "TRANSPORT_ERROR" or record["http_status"] in TRANSIENT_HTTP_STATUSES
            record["retry_in_seconds"] = attempt if transient and attempt < MAX_SEND_ATTEMPTS else None
            record["retries_exhausted"] = transient and attempt == MAX_SEND_ATTEMPTS
            if record["retry_in_seconds"] is None:
                break
            record["completed_ts"] = datetime.now().astimezone().isoformat()
            log_transmission(path, record)
            # SIGINT/SIGTERM wake this wait, preventing the next retry from sending.
            # Section 11.2 step 11: backoff also ends at T1; no retry starts afterward.
            remaining = (args.t1 - datetime.now(timezone.utc)).total_seconds()
            if remaining > 0:
                stop_requested.wait(min(record["retry_in_seconds"], remaining))
    except Exception as exc:
        record.update(reason_code="SENDER_ERROR", error=str(exc))
        logger.exception("Failed to send %s", args.csv)
    finally:
        record["completed_ts"] = datetime.now().astimezone().isoformat()
        log_transmission(path, record)
    # A failed or interrupted send remains unmarked so it can be investigated/retried.
    if record["status"] == "success":
        completed.touch()

def setup_scheduler(path: Path, t0: datetime, t1: datetime) -> None:
    file_paths = glob.glob(f"{path}/*.csv")
    for file_path in file_paths:
        if stop_requested.is_set():
            break
        try:
            df = pd.read_csv(file_path, sep=";")
            run_date = pd.to_datetime(df.iloc[0]["dokument_erstellungszeitpunkt"]).to_pydatetime().astimezone(timezone.utc)
            # Section 4.3: reject an incompatible schedule before replay is resumed.
            if not t0 <= run_date < t1:
                raise ValueError(f"Snapshot outside [T0, T1): {file_path}")
            if Path(file_path).with_suffix(".done").exists():
                continue
            args = snapshot_args(Path(file_path), t0, t1)
            scheduler.add_job(
                send_job, trigger="date", run_date=run_date, args=[args],
                id=str(Path(file_path).resolve()), replace_existing=True,
                # Recovery tolerance is separate from the NFR-003 5s/30s targets.
                misfire_grace_time=60,
            )
        except Exception:
            logger.exception("Failed to schedule %s", file_path)
            raise
    for job in scheduler.get_jobs():
        job.modify(misfire_grace_time=60)

def report_timing(path: Path, t0: datetime, t1: datetime) -> dict:
    # NFR-003: count each scheduled message once, using its worst attempt deviation.
    # This prevents retries from inflating the 99% denominator or hiding a late retry.
    manifest = json.loads((path / "cda" / "manifest.json").read_text(encoding="utf-8"))
    expected = {record["document_id"]: name for name, record in manifest["documents"].items()}
    window = {"t0": t0.astimezone(timezone.utc).isoformat(), "t1": t1.astimezone(timezone.utc).isoformat()}
    deviations = {}
    log_path = path / "transmissions.jsonl"
    if log_path.exists():
        with log_path.open(encoding="utf-8") as log_file:
            for line in log_file:
                record = json.loads(line)
                if record["status"] == "started" or not record.get("http_attempted") or any(record.get(key) != value for key, value in window.items()):
                    continue
                document_id = record["document_id"]
                if document_id in expected:
                    deviations[document_id] = max(deviations.get(document_id, 0), abs(record["dispatch_delay_seconds"]))
    within_5s = sum(delay <= 5 for delay in deviations.values())
    over_30s = sum(delay > 30 for delay in deviations.values())
    summary = {
        "requirement_id": "NFR-003",
        **window,
        "expected_count": len(expected),
        "dispatched_count": len(deviations),
        "within_5s_count": within_5s,
        "over_5s_count": len(deviations) - within_5s,
        "over_30s_count": over_30s,
        "maximum_deviation_seconds": max(deviations.values(), default=None),
        "not_dispatched": sorted(expected[document_id] for document_id in expected.keys() - deviations.keys()),
        "violations": [
            {"snapshot": expected[document_id], "document_id": document_id, "deviation_seconds": delay, "over_30s": delay > 30}
            for document_id, delay in deviations.items() if delay > 5
        ],
        "timing_passed": bool(expected) and len(deviations) == len(expected) and within_5s * 100 >= len(expected) * 99 and over_30s == 0,
    }
    summary_path = path / "timing_summary.json"
    temporary_path = summary_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary_path.replace(summary_path)
    logger.info("NFR-003 timing result: %s; report: %s", "passed" if summary["timing_passed"] else "failed", summary_path)
    return summary

def reconcile_transmissions(path: Path, t0: datetime, t1: datetime) -> dict:
    # REP-FR-002 / REC-FR-001 / NFR-006 (sender side): account for every prepared row.
    # HTTP acceptance is recorded here; DWH import/inference reconciliation is separate.
    manifest = json.loads((path / "cda" / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["documents"]
    by_document = {record["document_id"]: name for name, record in expected.items()}
    window = {"t0": t0.astimezone(timezone.utc).isoformat(), "t1": t1.astimezone(timezone.utc).isoformat()}
    latest = {}
    attempts = {name: set() for name in expected}
    unmatched = []
    log_path = path / "transmissions.jsonl"
    if log_path.exists():
        with log_path.open(encoding="utf-8") as log_file:
            for line_number, line in enumerate(log_file, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    unmatched.append({"line": line_number, "reason_code": "INVALID_LOG_RECORD"})
                    continue
                if not isinstance(record, dict):
                    unmatched.append({"line": line_number, "reason_code": "INVALID_LOG_RECORD"})
                    continue
                if any(record.get(key) != value for key, value in window.items()):
                    continue
                name = Path(record.get("csv_path", "")).name
                if name not in expected:
                    name = by_document.get(record.get("document_id"))
                if name is None:
                    unmatched.append({"line": line_number, "document_id": record.get("document_id"), "reason_code": "UNKNOWN_SNAPSHOT"})
                    continue
                if record.get("document_id") and record["document_id"] != expected[name]["document_id"]:
                    unmatched.append({"line": line_number, "document_id": record["document_id"], "reason_code": "DOCUMENT_ID_MISMATCH"})
                    record = {**record, "status": "failed", "reason_code": "DOCUMENT_ID_MISMATCH"}
                if record.get("attempt_id") and (record.get("http_attempted") or record.get("status") == "started"):
                    attempts[name].add(record["attempt_id"])
                # REP-FR-002: a later retry outcome supersedes the earlier attempt's state.
                latest[name] = {**record, "log_line": line_number}

    counts = dict.fromkeys(("successful", "failed", "missed", "interrupted"), 0)
    rows = {}
    interrupted = stop_requested.is_set() or datetime.now(timezone.utc) < t1
    for name, prepared in expected.items():
        record = latest.get(name, {})
        status = record.get("status")
        reason = record.get("reason_code")
        marker_exists = (path / name).with_suffix(".done").exists()
        if status == "success":
            if (
                record.get("http_attempted") and record.get("http_status") in (200, 201)
                and record.get("document_id") == prepared["document_id"]
                and record.get("cda_sha256") == prepared["cda_sha256"]
            ):
                status, reason = "successful", "HTTP_ACCEPTED"
            else:
                status, reason = "failed", "UNVERIFIED_HTTP_ACCEPTANCE"
        elif status == "started" or (status == "failed" and record.get("retry_in_seconds") is not None):
            # The replay ended without a terminal receipt for this attempt/retry sequence.
            status, reason = "interrupted", "NO_TERMINAL_RECORD"
        elif status is None:
            # NFR-006: a stale completion marker cannot stand in for this run's receipt.
            if marker_exists:
                status, reason = "failed", "UNVERIFIED_DONE_MARKER"
            else:
                status = "interrupted" if interrupted else "missed"
                reason = "REPLAY_INTERRUPTED" if interrupted else "NO_TRANSMISSION_RECORD"
        elif status not in {"failed", "missed", "interrupted"}:
            status, reason = "failed", "UNKNOWN_TRANSMISSION_STATUS"
        counts[status] += 1
        rows[name] = {
            **{key: prepared[key] for key in ("snapshot_id", "document_id", "hospital_id", "encounter_id", "patient_id", "scheduled_ts", "cda_path", "cda_sha256")},
            "status": status,
            "reason_code": reason,
            "attempt_count": len(attempts[name]),
            "http_status": record.get("http_status"),
            "error": record.get("error"),
            "last_log_line": record.get("log_line"),
            "done_marker_exists": marker_exists,
        }
    summary = {
        "scope": "sender_transmissions",
        "requirement_ids": ["REP-FR-002", "REC-FR-001", "REC-FR-003", "NFR-006"],
        **window,
        "generated_ts": datetime.now(timezone.utc).isoformat(),
        "expected_count": manifest["expected_count"],
        "accounted_count": len(rows),
        "counts": counts,
        "rows": rows,
        "unmatched_records": unmatched,
        "dwh_import_status": "not_verified",
        "reconciliation_passed": bool(rows) and len(rows) == manifest["expected_count"] == counts["successful"] and len(by_document) == len(rows) and not unmatched,
    }
    # REC-FR-003 (sender side): retain both machine-readable and readable summaries.
    text_report = "\n".join([
        "Sender transmission reconciliation",
        f"Window: {window['t0']} to {window['t1']} (exclusive)",
        f"Expected: {summary['expected_count']}; accounted: {len(rows)}",
        *(f"{status}: {count}" for status, count in counts.items()),
        f"Result: {'passed' if summary['reconciliation_passed'] else 'failed'} (sender only)",
        "DWH imports: not verified",
        *(f"{name}: {row['status']} ({row['reason_code']}); attempts={row['attempt_count']}; document={row['document_id']}" for name, row in rows.items()),
        f"Unmatched log records: {len(unmatched)}",
        *(f"Line {record['line']}: {record['reason_code']}" for record in unmatched),
        "",
    ])
    for suffix, content in (("json", json.dumps(summary, indent=2, ensure_ascii=False)), ("txt", text_report)):
        summary_path = path / f"reconciliation_summary.{suffix}"
        temporary_path = summary_path.with_suffix(".tmp")
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(summary_path)
    logger.info("Sender reconciliation: %s; counts: %s", "passed" if summary["reconciliation_passed"] else "failed", counts)
    return summary

def run_replay(path: Path, t0: datetime, t1: datetime) -> dict:
    if datetime.now(timezone.utc) >= t1:
        raise ValueError("The test window has already ended")
    missed_listener = partial(log_missed_job, t0=t0, t1=t1)
    scheduler.add_listener(missed_listener, EVENT_JOB_MISSED)
    scheduler.start(paused=True)
    try:
        setup_scheduler(path, t0, t1)
        if not stop_requested.is_set():
            scheduler.resume()
        # Section 4.3: stay operational through T1 even if the last job finishes early.
        while not stop_requested.is_set():
            remaining = (t1 - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                break
            stop_requested.wait(min(0.5, remaining))
    finally:
        # Section 11.2 step 11: stop scheduling, then drain active work before reporting.
        scheduler.pause()
        scheduler.shutdown(wait=True)
        scheduler.remove_listener(missed_listener)
        reconciliation = reconcile_transmissions(path, t0, t1)
        summary = report_timing(path, t0, t1)
        summary["reconciliation_passed"] = reconciliation["reconciliation_passed"]
    return summary

def log_interruption(signum, frame) -> None:
    stop_requested.set()
    logger.warning("Received signal %s; stopping scheduled jobs", signum)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", help="Build, validate, and archive all CDAs without starting replay")
    parser.add_argument("--t0", help="Timezone-aware ISO timestamp for the start of replay")
    parser.add_argument("--t1", help="Exclusive end of replay; defaults to T0 + 24 hours")
    options = parser.parse_args()
    if not options.prepare_only and not options.t0:
        parser.error("--t0 is required for replay")
    if options.t1 and not options.t0:
        parser.error("--t1 requires --t0")
    try:
        window = parse_test_window(options.t0, options.t1) if options.t0 else None
    except ValueError as exc:
        parser.error(str(exc))
    if window and not options.prepare_only and datetime.now(timezone.utc) >= window[1]:
        parser.error("The test window has already ended")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(base_path / "scheduler.log"), logging.StreamHandler()],
    )
    signal.signal(signal.SIGINT, log_interruption)
    signal.signal(signal.SIGTERM, log_interruption)
    cda_csv = base_path / "aktin_cda_day.csv"

    if not cda_csv.exists():
        raise SystemExit("Create simulated data first")

    df = pd.read_csv(cda_csv)
    df = map_columns(df)
    dfs = split_rows(df)

    rows_path = base_path / "rows"
    save_rows(dfs, rows_path)
    # Section 11.1 step 5: all CDAs must pass preparation before replay can start.
    try:
        prepare_cdas(rows_path)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if options.prepare_only:
        raise SystemExit(0)

    try:
        summary = run_replay(rows_path, *window)
    except ValueError as exc:
        raise SystemExit(str(exc))
    # REP-FR-002 / NFR-006: timing alone cannot pass a run with unaccepted messages.
    if not summary["timing_passed"] or not summary["reconciliation_passed"]:
        raise SystemExit(1)
