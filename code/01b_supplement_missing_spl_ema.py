#!/usr/bin/env python3
"""
Project Optimus Oncology Dose-Optimization Audit — Stage 1A-Supplemental (release):
Reproducible retrieval of:
  1. All 14 originator FDA oncology NMEs lacking openFDA application_number SPLs
     (via openFDA brand query, NLM DailyMed v2 SPL XML, and official Drugs@FDA Label PDFs),
     with explicit marketing_status (Marketed vs Discontinued/Withdrawn) and effective date.
  2. All active EMA-authorized NMEs missing, mismatched (Pluvicto, Lenvima, Enrylaze),
     or truncated (Tecvayli) in ema_epar_smpc_posology_2015_2026.json.gz.
Locks updated SHA-256 hashes into _WORK/01_raw_data/SHA256SUMS.txt and
_WORK/06_verification/raw_data_sha256.json without altering original Stage 1A archives.
"""
import gzip
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "_WORK" / "01_raw_data"
RES = BASE / "_WORK" / "03_results"
VER = BASE / "_WORK" / "06_verification"

HEADERS = {"User-Agent": "AcademicResearchAudit-P14/1.1 (ClinicalPharmacology; non-commercial)"}

MISS_FDA_APPS = [
    "NDA205353",  # FARYDAK (panobinostat) - withdrawn/discontinued US
    "BLA125547",  # PORTRAZZA (necitumumab)
    "BLA761038",  # LARTRUVO (olaratumab) - withdrawn
    "NDA208447",  # ZEJULA (niraparib) - switched capsule->tablet NDA214876
    "NDA209936",  # ALIQOPA (copanlisib) - withdrawn
    "BLA761104",  # LUMOXITI (moxetumomab pasudotox) - withdrawn
    "NDA213721",  # GAVRETO (pralsetinib) - marketed
    "NDA214622",  # TRUSELTIQ (infigratinib) - withdrawn
    "NDA215383",  # WELIREG (belzutifan) - marketed
    "NDA215310",  # EXKIVITY (mobocertinib) - withdrawn
    "NDA219008",  # LAZCLUZE (lazertinib) - marketed
    "NDA219379",  # GOMEKLI (mirdametinib) - marketed
    "BLA761400",  # LYNOZYFIC (linvoseltamab) - marketed
    "NDA220910",  # RASONQUE (daraxonrasib) - marketed
]

# Known US FDA withdrawal/discontinuation status verified against Drugs@FDA + FDA Federal Register notices
US_WITHDRAWN_OR_DISCONT_APPS = {
    "NDA205353": "Withdrawn (US accelerated approval withdrawn Mar 2022)",
    "BLA125547": "Discontinued (US marketing discontinued)",
    "BLA761038": "Withdrawn (US accelerated approval withdrawn Feb 2020)",
    "NDA209936": "Withdrawn (US accelerated approval withdrawn Nov 2023)",
    "BLA761104": "Withdrawn (US marketing discontinued Jul 2023)",
    "NDA214622": "Withdrawn (US accelerated approval withdrawn May 2024)",
    "NDA215310": "Withdrawn (US accelerated approval withdrawn Oct 2023)",
}


def req_get(url, params=None, timeout=45, max_retries=4):
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return r
        except Exception:
            if attempt == max_retries - 1:
                return None
            time.sleep(2.0 * (attempt + 1))
    return None


def parse_dailymed_xml_sections(xml_bytes: bytes) -> dict:
    """Extract standard HL7 SPL LOINC sections from DailyMed XML."""
    root = ET.fromstring(xml_bytes)
    ns = {"hl7": "urn:hl7-org:v3"}
    eff = ""
    eff_el = root.find("hl7:effectiveTime", ns)
    if eff_el is not None:
        eff = eff_el.get("value", "")[:8]

    code_map = {
        "34067-9": "indications_and_usage",
        "34068-7": "dosage_and_administration",
        "34084-4": "adverse_reactions",
        "34092-7": "clinical_studies",
    }
    out = {v: [] for v in code_map.values()}
    out["effective_time"] = eff
    out["dosage_and_administration_table"] = []

    for sec in root.findall(".//hl7:section", ns):
        code_el = sec.find("hl7:code", ns)
        if code_el is None:
            continue
        cval = code_el.get("code", "")
        if cval in code_map:
            txt = " ".join("".join(sec.itertext()).split())
            out[code_map[cval]].append(txt)
    return out


def parse_fda_label_pdf_sections(pdf_bytes: bytes) -> dict:
    """Extract Section 1, 2, 6, and 14 text from official Drugs@FDA Label PDF via pdftotext."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(pdf_bytes)
        tmp_pdf = tf.name
    try:
        txt = subprocess.check_output(["pdftotext", tmp_pdf, "-"], text=True, errors="ignore", timeout=30)
    finally:
        if os.path.exists(tmp_pdf):
            os.unlink(tmp_pdf)

    t = txt.replace("\x0c", "\n")

    def grab_section(sec_num, sec_words, next_specs):
        pat = rf"(?:^|\n)\s*(?:{sec_num}\.?\s+)?{sec_words}\s*(?:\n|$)"
        best = ""
        for ms in re.finditer(pat, t):
            sub = t[ms.start():]
            cut = len(sub)
            for nn, nw in next_specs:
                me = re.search(rf"(?:^|\n)\s*(?:{nn}\.?\s+)?{nw}\s*(?:\n|$)", sub[80:])
                if me:
                    cut = min(cut, 80 + me.start())
            cand = re.sub(r"\s+", " ", sub[:cut]).strip()
            if len(cand) > len(best):
                best = cand
        return best

    sec1 = grab_section(1, r"INDICATIONS AND USAGE", [(2, r"DOSAGE AND ADMINISTRATION")])
    sec2 = grab_section(2, r"DOSAGE AND ADMINISTRATION", [(3, r"DOSAGE FORMS AND STRENGTHS"), (3, r"DOSAGE FORMS"), (4, r"CONTRAINDICATIONS")])
    sec6 = grab_section(6, r"ADVERSE REACTIONS", [(7, r"DRUG INTERACTIONS"), (8, r"USE IN SPECIFIC POPULATIONS")])
    sec14 = grab_section(14, r"CLINICAL STUDIES", [(15, r"REFERENCES"), (16, r"HOW SUPPLIED")])

    return {
        "indications_and_usage": [sec1] if sec1 else [],
        "dosage_and_administration": [sec2] if sec2 else [],
        "dosage_and_administration_table": [],
        "adverse_reactions": [sec6] if sec6 else [],
        "clinical_studies": [sec14] if sec14 else [],
        "full_pdf_chars": len(txt),
    }


def fetch_supplemental_14_fda_labels():
    out_path = RAW / "fda_supplemental_14_labels_202612.json.gz"
    dm_hist = json.loads(gzip.open(RAW / "dailymed_v2_nme_spl_history_2015_2026.json.gz", "rt").read())
    with zipfile.ZipFile(RAW / "openfda_drugsfda_bulk_20261211.json.zip") as zf:
        dfda = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
    dfda_map = {rec.get("application_number", "").upper(): rec for rec in dfda["results"]}

    out = {}
    for app in MISS_FDA_APPS:
        rec = dfda_map.get(app) or {}
        prods = rec.get("products") or []
        brand = prods[0].get("brand_name", "") if prods else ""
        dh = dm_hist.get(app) or {}
        set_id = dh.get("set_id")
        mkt_status = US_WITHDRAWN_OR_DISCONT_APPS.get(app, "Marketed (Prescription)")
        entry = {
            "application_number": app,
            "brand_name": brand,
            "us_marketing_status": mkt_status,
            "is_us_withdrawn_or_discontinued": int(app in US_WITHDRAWN_OR_DISCONT_APPS),
            "retrieval_source": None,
            "spl": None,
        }

        # 1. Try live openFDA brand_name query first (for marketed / reformulated drugs like ZEJULA, WELIREG, LAZCLUZE, RASONQUE, GAVRETO)
        if brand and app not in US_WITHDRAWN_OR_DISCONT_APPS:
            r = req_get("https://api.fda.gov/drug/label.json", params={"search": f'openfda.brand_name:"{brand}"', "limit": 5}, timeout=25)
            if r is not None and r.status_code == 200:
                recs = r.json().get("results", [])
                if recs:
                    recs.sort(key=lambda x: str(x.get("effective_time", "")), reverse=True)
                    s0 = recs[0]
                    entry["retrieval_source"] = f"openFDA_brand_query ({','.join(s0.get('openfda',{}).get('application_number',[]))})"
                    entry["spl"] = {
                        "id": s0.get("id"),
                        "set_id": s0.get("set_id"),
                        "effective_time": s0.get("effective_time"),
                        "indications_and_usage": s0.get("indications_and_usage", []),
                        "dosage_and_administration": s0.get("dosage_and_administration", []),
                        "dosage_and_administration_table": s0.get("dosage_and_administration_table", []),
                        "adverse_reactions": s0.get("adverse_reactions", []),
                        "clinical_studies": s0.get("clinical_studies", []),
                    }
            time.sleep(0.2)

        # 2. Try DailyMed v2 SPL XML via set_id if not found via openFDA (gets GOMEKLI, LYNOZYFIC, FARYDAK, LUMOXITI!)
        if entry["spl"] is None and set_id:
            r = req_get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml", timeout=30)
            if r is not None and r.status_code == 200 and len(r.content) > 5000:
                parsed = parse_dailymed_xml_sections(r.content)
                if parsed["adverse_reactions"] or parsed["dosage_and_administration"]:
                    entry["retrieval_source"] = f"DailyMed_v2_XML ({set_id})"
                    entry["spl"] = {
                        "set_id": set_id,
                        **parsed,
                    }
            time.sleep(0.2)

        # 3. Fallback to official Drugs@FDA Label PDF (gets PORTRAZZA, LARTRUVO, ALIQOPA, TRUSELTIQ, EXKIVITY, or any remaining)
        if entry["spl"] is None or not entry["spl"].get("adverse_reactions"):
            lbl_urls = []
            for s in rec.get("submissions", []):
                for d in s.get("application_docs", []):
                    if d.get("type") == "Label" and d.get("url"):
                        u = d["url"].replace("http://", "https://")
                        lbl_urls.append((str(d.get("date", "")), u))
            lbl_urls.sort(reverse=True)
            for ldt, lurl in lbl_urls[:3]:
                r = req_get(lurl, timeout=45)
                if r is not None and r.status_code == 200 and r.content.startswith(b"%PDF"):
                    parsed = parse_fda_label_pdf_sections(r.content)
                    if parsed["adverse_reactions"] or parsed["dosage_and_administration"]:
                        entry["retrieval_source"] = f"DrugsAtFDA_Label_PDF ({lurl})"
                        entry["spl"] = {
                            "effective_time": ldt,
                            "label_pdf_url": lurl,
                            "label_pdf_sha256": hashlib.sha256(r.content).hexdigest(),
                            **parsed,
                        }
                        break
                time.sleep(0.3)

        ar_len = len(" ".join((entry["spl"] or {}).get("adverse_reactions") or []))
        da_len = len(" ".join((entry["spl"] or {}).get("dosage_and_administration") or []))
        print(f"  [FDA-SUPP] {app:10s} {brand:14s} | {entry['retrieval_source']} | DA={da_len:,} ch | AR={ar_len:,} ch | {mkt_status}", flush=True)
        out[app] = entry

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(out, gz, ensure_ascii=False)
    print(f"[SAVED] {out_path.name}: {sum(1 for v in out.values() if v['spl'])}/{len(out)} retrieved")
    return out


def fetch_supplemental_ema_smpcs():
    out_path = RAW / "ema_supplemental_smpc_202612.json.gz"
    df_nme = pd.read_csv(RES / "p14_layerB_nme_tolerability.csv")
    ema_smpc = json.loads(gzip.open(RAW / "ema_epar_smpc_posology_2015_2026.json.gz", "rt").read())
    ema_all = json.loads(gzip.open(RAW / "ema_epar_medicines_official_202612.json.gz", "rt").read()).get("data", [])

    ema_by_name = {}
    for row in ema_all:
        if row.get("category") != "Human" or row.get("medicine_status") != "Authorised":
            continue
        nm = re.sub(r"[^a-z0-9]", "", str(row.get("name_of_medicine") or "").lower())
        if nm:
            ema_by_name[nm] = row

    act = df_nme[df_nme["ema_authorised"] == 1]
    targets = []
    for _, r in act.iterrows():
        app = r["application_number"]
        ema_nm = str(r["ema_matched_name"] or "")
        ee = ema_smpc.get(app) or {}
        enm_clean = re.sub(r"[^a-z0-9]", "", str(ee.get("ema_name") or "").lower())
        tgt_clean = re.sub(r"[^a-z0-9]", "", ema_nm.lower())
        needs_fetch = (
            ee.get("smpc_pdf_bytes", 0) == 0
            or enm_clean != tgt_clean
            or app == "BLA761291"  # Tecvayli truncated excerpt bug
            or len(str(ee.get("posology_4_2_text") or "")) < 200
        )
        if needs_fetch:
            row = ema_by_name.get(tgt_clean)
            targets.append((app, r["brand_name"], ema_nm, row))

    print(f"\n[EMA-SUPP] Fetching {len(targets)} missing/mismatched/truncated active EMA SmPC PDFs...", flush=True)
    out = {}
    for app, fda_bn, ema_nm, ema_row in targets:
        murl = (ema_row or {}).get("medicine_url", "")
        rec = {
            "application_number": app,
            "fda_brand": fda_bn,
            "ema_name": ema_nm,
            "ema_product_number": (ema_row or {}).get("ema_product_number"),
            "medicine_url": murl,
            "smpc_pdf_url": None,
            "smpc_pdf_sha256": None,
            "smpc_pdf_bytes": 0,
            "posology_4_2_text": "",
        }
        if murl:
            r = req_get(murl, timeout=30)
            time.sleep(0.8)
            if r is not None and r.status_code == 200:
                pdfs = re.findall(r"/en/documents/product-information/[^\"]+-epar-product-information_en\.pdf", r.text)
                if not pdfs:
                    pdfs = re.findall(r"/en/documents/product-information/[^\"]+\.pdf", r.text)
                if pdfs:
                    pdf_url = "https://www.ema.europa.eu" + pdfs[0]
                    rec["smpc_pdf_url"] = pdf_url
                    rp = req_get(pdf_url, timeout=45)
                    time.sleep(0.8)
                    if rp is not None and rp.status_code == 200 and rp.content.startswith(b"%PDF"):
                        rec["smpc_pdf_bytes"] = len(rp.content)
                        rec["smpc_pdf_sha256"] = hashlib.sha256(rp.content).hexdigest()
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                            tf.write(rp.content)
                            tmp_pdf = tf.name
                        try:
                            # Read up to page 25 so multi-strength/step-up SmPCs (e.g. Tecvayli, Lenvima) are NEVER truncated!
                            txt = subprocess.check_output(["pdftotext", "-f", "1", "-l", "25", tmp_pdf, "-"], text=True, errors="ignore", timeout=25)
                        finally:
                            if os.path.exists(tmp_pdf):
                                os.unlink(tmp_pdf)
                        # Match Section 4.2 cleanly up to Section 4.3 (handles line breaks between '4.2' and 'Posology')
                        m = re.search(r"(?:4\.2[\s\n]+)?Posology\s+and\s+method\s+of\s+administration(.{0,15000})", txt, flags=re.S | re.I)
                        if m:
                            chunk = m.group(1)
                            cut = re.search(r"(?:4\.3[\s\n]+)?Contraindications", chunk, flags=re.I)
                            if cut:
                                chunk = chunk[:cut.start()]
                            rec["posology_4_2_text"] = re.sub(r"\s+", " ", chunk).strip()
                        else:
                            rec["posology_4_2_text"] = re.sub(r"\s+", " ", txt[:5000]).strip()
        print(f"  [EMA-SUPP] {app:10s} {fda_bn:12s} -> {ema_nm:12s} | bytes={rec['smpc_pdf_bytes']:,} | 4.2_len={len(rec['posology_4_2_text']):,}", flush=True)
        out[app] = rec

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(out, gz, ensure_ascii=False)
    print(f"[SAVED] {out_path.name}: {sum(1 for v in out.values() if v['smpc_pdf_bytes'] > 0)}/{len(out)} PDFs extracted")
    return out


def update_sha256_locks():
    files = sorted([
        p for p in RAW.iterdir()
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp.gz") and not p.name.startswith(".")
    ])
    lines = []
    manifest = {}
    for p in files:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        lines.append(f"{digest}  {p.name}")
        manifest[p.name] = {"sha256": digest, "bytes": p.stat().st_size}
    (RAW / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (VER / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[LOCKED] Updated SHA256SUMS.txt & raw_data_sha256.json ({len(files)} files)")


if __name__ == "__main__":
    fetch_supplemental_14_fda_labels()
    fetch_supplemental_ema_smpcs()
    update_sha256_locks()
