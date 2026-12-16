"""Build the static online demo for Vercel: deploy/vercel_demo/ (no server, no models).

Run from the project root:
    python deploy/build_vercel_demo.py --capture    run the final system on the 4 dashboard examples, save the
                                                    results in deploy/vercel/saved/, then build the site
    python deploy/build_vercel_demo.py              rebuild the site from the saved results (no models)

The capture leaves the running system untouched: it builds its own copy of the API (api.main.create_app) with a
throwaway request log, and points the evidence / translation / full-text caches at temporary copies, so nothing
under logs/ or data/ is written. Nothing in api/ or src/ is edited; the site uses copies of api/static/ plus
deploy/vercel/demo.js, which answers the dashboard's API requests from the saved results.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "api" / "static"
TEMPLATE = ROOT / "deploy" / "vercel"
SAVED = TEMPLATE / "saved"
OUT = ROOT / "deploy" / "vercel_demo"


def fingerprint(paths) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}


def capture() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.pop("FYP_SYSTEM_VERSION", None)                # the default system: final
    sys.path.insert(0, str(ROOT))
    import src.config as config

    originals = [config.EVIDENCE_CACHE, config.TRANSLATION_CACHE, config.FULLTEXT_CACHE]
    before = fingerprint(originals)
    tmp = Path(tempfile.mkdtemp(prefix="fyp_demo_capture_"))
    for name in ("EVIDENCE_CACHE", "TRANSLATION_CACHE", "FULLTEXT_CACHE"):
        src_path = getattr(config, name)
        copy = tmp / src_path.name
        if src_path.exists():
            shutil.copy2(src_path, copy)
        setattr(config, name, copy)                           # set before the pipeline modules import it

    from fastapi.testclient import TestClient
    from api.main import create_app

    examples = json.loads((STATIC / "examples.json").read_text(encoding="utf-8"))
    (SAVED / "results").mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(db_path=tmp / "requests.sqlite3", preload=True)) as client:
        system = client.get("/system").json()
        assert system["system_version"] == "final", system
        for ex in examples:
            r = client.post("/verify", json={"article": ex["article"]})
            r.raise_for_status()
            body = r.json()
            (SAVED / "results" / f"{ex['id']}.json").write_text(json.dumps(body, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
            print(f"{ex['id']:12} {ex['name']:14} -> {body['verdict']} ({body['final_score']})", flush=True)
        stats = client.get("/stats").json()
    system["saved_on"] = datetime.date.today().strftime("%d %b %Y")
    (SAVED / "system.json").write_text(json.dumps(system, indent=1), encoding="utf-8")
    (SAVED / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    after = fingerprint(originals)
    assert before == after, "the project's cache files changed during the capture"
    print("project cache files unchanged:", ", ".join(before))


def build() -> None:
    if not (SAVED / "system.json").exists():
        sys.exit("no saved results yet: run with --capture first")
    for p in OUT.rglob("*") if OUT.exists() else []:
        rel = p.relative_to(OUT).parts
        if p.is_file() and not any(part.startswith(".") for part in rel):   # keep .vercel/ (project link) etc.
            p.unlink()                                        # files only: OneDrive refuses folder deletes
    (OUT / "static" / "demo").mkdir(parents=True, exist_ok=True)
    for name in ("app.js", "style.css", "examples.json"):
        shutil.copy2(STATIC / name, OUT / "static" / name)
    shutil.copy2(TEMPLATE / "demo.js", OUT / "static" / "demo.js")
    shutil.copytree(SAVED, OUT / "static" / "demo", dirs_exist_ok=True)

    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app_tag = next(line for line in html.splitlines() if 'src="/static/app.js' in line)
    html = html.replace(app_tag, '  <script src="/static/demo.js"></script>\n' + app_tag)
    html = html.replace("</head>", "  <style>.demo-banner{margin-top:16px}</style>\n</head>", 1)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(TEMPLATE / "vercel.json", OUT / "vercel.json")
    files = [p for p in OUT.rglob("*") if p.is_file()]
    print(f"built {OUT.relative_to(ROOT)}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e3:.0f} KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", action="store_true", help="re-run the final system on the 4 examples first")
    args = ap.parse_args()
    if args.capture:
        capture()
    build()
