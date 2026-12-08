"""Load malaysia_crm_reviews/*.json into the annotation DB.

Each JSON file (``<candidate_id>_<name>.json``) holds ``profile`` (structured
fields) and ``normalized_text`` (resume text). They are mirrored into the same
``structured_extractions`` / ``raw_extractions`` tables the extraction pipeline
writes, so every annotation query and the save-back on completion work unchanged.

Insert-only: a candidate already in the DB is never overwritten, because the
annotation tool writes human corrections back into structured_extractions.
"""
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER,
    folder_path TEXT NOT NULL,
    filenames TEXT NOT NULL,
    raw_text TEXT,
    resume_language TEXT DEFAULT 'English',
    text_length INTEGER DEFAULT 0,
    pdf_page_count INTEGER,
    extraction_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(candidate_id, filenames)
);
CREATE TABLE IF NOT EXISTS structured_extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL UNIQUE,
    raw_extraction_id INTEGER REFERENCES raw_extractions(id) ON DELETE SET NULL,
    name TEXT, email TEXT, phone TEXT, date_of_birth TEXT, location TEXT, nationality TEXT,
    skills_raw TEXT, skills_json TEXT, experience_raw TEXT, experience_json TEXT,
    education_raw TEXT, education_json TEXT,
    summary TEXT, certifications TEXT, languages TEXT, projects TEXT, achievements TEXT,
    references_info TEXT, hobbies TEXT,
    extraction_method TEXT DEFAULT 'Unknown', ai_assisted INTEGER DEFAULT 0,
    extraction_status TEXT DEFAULT 'Pending', notes TEXT DEFAULT '',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    reviewed INTEGER DEFAULT 0, review_notes TEXT,
    function TEXT DEFAULT '', industry TEXT DEFAULT '', linkedin TEXT DEFAULT '',
    github TEXT DEFAULT '', hard_skills_json TEXT DEFAULT '', soft_skills_json TEXT DEFAULT '',
    tags_json TEXT DEFAULT ''
);
"""


def _text(v, sep=", ") -> str:
    """CRM fields are usually strings but some files hold lists/dicts; flatten to text."""
    if v is None:
        return ""
    if isinstance(v, list):
        return sep.join(t for t in (_text(x) for x in v) if t)
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_text(x)}" for k, x in v.items() if _text(x))
    return str(v)


def _span(frm, to, current=False):
    to = to or ("Present" if current else "")
    return " - ".join(x for x in (frm, to) if x)


def profile_to_row(p: dict) -> dict:
    """Map a CRM profile onto structured_extractions columns (formats match ner_schema readers)."""
    tags = [t for t in p.get("tags") or [] if isinstance(t, str) and t.strip()]
    jobs = [j for j in p.get("work_experience") or [] if isinstance(j, dict)]
    edus = [e for e in p.get("education") or [] if isinstance(e, dict)]
    positions = [{
        "organization": _text(j.get("company")),
        "title": _text(j.get("title")),
        "date": _span(_text(j.get("from")), _text(j.get("to")), j.get("current_job")),
        "location": _text(j.get("work_location")),
        "responsibilities": [ln.strip() for ln in _text(j.get("responsibility"), sep="\n").splitlines() if ln.strip()],
    } for j in jobs]
    education = [{
        "institution": _text(e.get("school")),
        "degree": _text(e.get("degree")),
        "field_of_study": _text(e.get("major")),
        "date": _span(_text(e.get("from")), _text(e.get("to"))),
        "gpa": "",
    } for e in edus]
    langs = [l for l in p.get("languages") or [] if isinstance(l, dict)]
    t = lambda k: _text(p.get(k))  # noqa: E731
    return {
        "name": t("name"), "email": t("email"), "phone": t("phone"),
        "date_of_birth": t("date_of_birth"), "location": t("current_location"),
        "nationality": "",
        "skills_raw": ", ".join(tags), "skills_json": json.dumps(tags, ensure_ascii=False),
        "tags_json": json.dumps(tags, ensure_ascii=False),
        "experience_raw": "\n".join(f"{x['title']} - {x['organization']} ({x['date']})" for x in positions),
        "experience_json": json.dumps({"positions_with_responsibilities": positions}, ensure_ascii=False),
        "education_raw": "\n".join(f"{x['degree']} {x['field_of_study']} - {x['institution']} ({x['date']})" for x in education),
        "education_json": json.dumps(education, ensure_ascii=False),
        "summary": t("summary"),
        "certifications": t("certifications"),
        "languages": ", ".join(f"{_text(l.get('language'))} ({_text(l.get('proficiency'))})" if l.get("proficiency")
                               else _text(l.get("language")) for l in langs),
        "projects": _text(p.get("project_experience"), sep=" || "),  # ner_schema splits projects on " || "
        "function": t("function"), "industry": t("industry"), "linkedin": t("linkedin"),
        "extraction_method": "malaysia_crm_reviews", "extraction_status": "Imported",
    }


REF_RE = re.compile(r"^(?:TG-M_)?(\d+)_")  # "43006_Name.json" or "TG-M_05108_Name.json"


def candidate_files(folder: Path) -> Dict[int, Path]:
    """candidate_id -> file. TG-M_NNNNN maps to NNNNN (plain ids start at 43006, so they
    don't overlap today); when an id has several files (name re-spellings) the newest wins."""
    picked: Dict[int, Path] = {}
    for f in folder.glob("*.json"):
        m = REF_RE.match(f.name)
        if not m:
            continue
        cid = int(m.group(1))
        if cid in picked and (picked[cid].name.startswith("TG-M_") != f.name.startswith("TG-M_")):
            raise ValueError(f"candidate id {cid} used by both {picked[cid].name!r} and {f.name!r}")
        if cid not in picked or f.stat().st_mtime > picked[cid].stat().st_mtime:
            picked[cid] = f
    return picked


def sync_crm_reviews(folder: str, db_path: str) -> dict:
    """Insert candidates from ``folder`` that are not in ``db_path`` yet. Returns counts."""
    src = Path(folder)
    if not src.is_dir():
        logger.warning(f"CRM reviews folder not found: {folder} — skipping import")
        return {"added": 0, "skipped": 0, "failed": []}
    files = candidate_files(src)
    unnamed = sum(1 for f in src.glob("*.json") if not REF_RE.match(f.name))
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        have = {r[0] for r in conn.execute("SELECT candidate_id FROM structured_extractions")}
        added, failed = 0, []
        for cid, f in sorted(files.items()):
            if cid in have:
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                row = profile_to_row(data.get("profile") or {})
                text = _text(data.get("normalized_text"), sep="\n")
            except (OSError, ValueError, AttributeError) as e:
                failed.append(f"{f.name}: {e}")
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO raw_extractions (candidate_id, folder_path, filenames, raw_text, text_length) "
                "VALUES (?, ?, ?, ?, ?)", (cid, str(src), f.name, text, len(text)))
            row.update(candidate_id=cid, raw_extraction_id=cur.lastrowid or None,
                       notes=f"crm_ref: {REF_RE.match(f.name).group(0).rstrip('_')}")
            conn.execute(f"INSERT INTO structured_extractions ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                         list(row.values()))
            added += 1
        conn.commit()
    finally:
        conn.close()
    skipped = len(files) - added - len(failed)
    logger.info(f"📥 CRM reviews: {added} added, {skipped} already present, {len(failed)} unreadable"
                + (f", {unnamed} without a candidate id in the filename" if unnamed else ""))
    for msg in failed[:5]:
        logger.warning(f"CRM import skipped {msg}")
    return {"added": added, "skipped": skipped, "failed": failed}
