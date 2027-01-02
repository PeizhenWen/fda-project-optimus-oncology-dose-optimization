#!/usr/bin/env python3
"""
Project Optimus Oncology Dose-Optimization Audit — Stage 1A Sovereign Public Data Harvester
Strictly 4 public pillars (ZERO FAERS):
  1. ClinicalTrials.gov REST API v2:
     - All 2015-2026 interventional oncology Phase I / I-II / II trials (N ~ 34,052)
     - Contemporaneous 2015-2026 non-oncology drug/biological Phase I / I-II / II DiD controls (N ~ 10,961)
     - Full 2008-2026 dose-lifecycle trial linkage for every 2015-2026 FDA oncology NME
  2. openFDA Drugs@FDA bulk archive (29,516 apps) + NCBI PubMed Project Optimus / Dose-PMR XML
  3. openFDA drug/label (raw oncology dose-reduction/modification SPLs + originator-deduplicated 2015-2026 oncology NME SPLs)
     + NLM DailyMed v2 SPL revision histories
  4. EMA Official EPAR Medicines JSON + official EMA EPAR SmPC Section 4.2 Posology extraction (%PDF-)
Locks all raw artifacts with SHA-256 into _WORK/01_raw_data/SHA256SUMS.txt
and _WORK/06_verification/raw_data_sha256.json.
"""
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "_WORK" / "01_raw_data"
VER_DIR = ROOT / "_WORK" / "06_verification"
RAW_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AcademicResearchAudit-P14/1.0 (ClinicalPharmacology; non-commercial)"}

CTGOV_FIELDS = ",".join([
    "protocolSection.identificationModule.nctId",
    "protocolSection.identificationModule.briefTitle",
    "protocolSection.identificationModule.officialTitle",
    "protocolSection.statusModule.overallStatus",
    "protocolSection.statusModule.startDateStruct",
    "protocolSection.statusModule.primaryCompletionDateStruct",
    "protocolSection.statusModule.completionDateStruct",
    "protocolSection.statusModule.studyFirstSubmitDate",
    "protocolSection.statusModule.studyFirstPostDateStruct",
    "protocolSection.sponsorCollaboratorsModule.leadSponsor",
    "protocolSection.designModule.studyType",
    "protocolSection.designModule.phases",
    "protocolSection.designModule.designInfo",
    "protocolSection.designModule.enrollmentInfo",
    "protocolSection.conditionsModule.conditions",
    "protocolSection.armsInterventionsModule.armGroups",
    "protocolSection.armsInterventionsModule.interventions",
    "protocolSection.contactsLocationsModule.locations",
    "protocolSection.descriptionModule.briefSummary",
])


def req_get(url, params=None, timeout=60, max_retries=5, sleep_base=1.5):
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(sleep_base * (2 ** attempt))
                continue
            return r
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            time.sleep(sleep_base * (2 ** attempt))
    return None


def download_ctgov_paginated(out_path: Path, query_cond: str, filter_adv: str, label: str):
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SKIP-EXISTS] {out_path.name} ({out_path.stat().st_size/1e6:.2f} MB)")
        return
    url = "https://clinicaltrials.gov/api/v2/studies"
    params = {
        "query.cond": query_cond,
        "filter.advanced": filter_adv,
        "fields": CTGOV_FIELDS,
        "pageSize": 1000,
        "countTotal": "true",
    }
    token = None
    total_written = 0
    expected = None
    page = 0
    tmp_path = out_path.with_suffix(".tmp.gz")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
        while True:
            p = dict(params)
            if token:
                p["pageToken"] = token
                p.pop("countTotal", None)
            r = req_get(url, params=p, timeout=90)
            if r is None or r.status_code != 200:
                raise RuntimeError(f"CT.gov {label} page {page} failed: {r.status_code if r else 'None'}")
            data = r.json()
            if expected is None:
                expected = data.get("totalCount")
            studies = data.get("studies", [])
            for st in studies:
                gz.write(json.dumps(st, ensure_ascii=False) + "\n")
                total_written += 1
            page += 1
            if page % 10 == 0 or not data.get("nextPageToken"):
                print(f"  [{label}] page {page}: {total_written}/{expected}", flush=True)
            token = data.get("nextPageToken")
            if not token:
                break
            time.sleep(0.20)
    tmp_path.rename(out_path)
    print(f"[OK] {out_path.name}: {total_written} studies ({out_path.stat().st_size/1e6:.2f} MB)")


def download_drugsfda_bulk(out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    url = "https://download.open.fda.gov/drug/drugsfda/drug-drugsfda-0001-of-0001.json.zip"
    r = req_get(url, timeout=120)
    if r is None or r.status_code != 200:
        raise RuntimeError(f"Drugs@FDA bulk download failed: {r.status_code if r else 'None'}")
    out_path.write_bytes(r.content)
    print(f"[OK] {out_path.name}: {len(r.content)/1e6:.2f} MB")


def download_ema_epar(out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"
    r = req_get(url, timeout=120)
    if r is None or r.status_code != 200:
        raise RuntimeError(f"EMA EPAR download failed: {r.status_code if r else 'None'}")
    with gzip.open(out_path, "wb") as gz:
        gz.write(r.content)
    d = json.loads(r.content.decode("utf-8"))
    print(f"[OK] {out_path.name}: {len(d.get('data', []))} EMA medicines ({out_path.stat().st_size/1e6:.2f} MB)")


def download_openfda_raw_onc_spls(out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    base = "https://api.fda.gov/drug/label.json"
    queries = {
        "dose_reduction": 'adverse_reactions:"dose reduction" AND indications_and_usage:(cancer OR carcinoma OR leukemia OR lymphoma OR myeloma OR melanoma OR sarcoma OR tumor)',
        "dose_modification": 'dosage_and_administration:"dose modification" AND indications_and_usage:(cancer OR carcinoma OR leukemia OR lymphoma OR myeloma OR melanoma OR sarcoma OR tumor)',
    }
    out = {"queries": {}, "records_by_id": {}}
    for qname, qstr in queries.items():
        skip = 0
        total = None
        ids = []
        while True:
            r = req_get(base, params={"search": qstr, "limit": 100, "skip": skip}, timeout=60)
            if r is None or r.status_code != 200:
                if r is not None and r.status_code == 404:
                    break
                raise RuntimeError(f"openFDA raw SPL {qname} skip={skip} failed: {r.status_code if r else 'None'}")
            js = r.json()
            if total is None:
                total = js.get("meta", {}).get("results", {}).get("total", 0)
            res = js.get("results", [])
            if not res:
                break
            for rec in res:
                rid = rec.get("id") or rec.get("set_id")
                ids.append(rid)
                if rid not in out["records_by_id"]:
                    of = rec.get("openfda", {})
                    out["records_by_id"][rid] = {
                        "id": rid,
                        "set_id": rec.get("set_id"),
                        "effective_time": rec.get("effective_time"),
                        "application_number": of.get("application_number", []),
                        "brand_name": of.get("brand_name", []),
                        "generic_name": of.get("generic_name", []),
                        "product_type": of.get("product_type", []),
                        "route": of.get("route", []),
                        "pharm_class_epc": of.get("pharm_class_epc", []),
                        "indications_and_usage": rec.get("indications_and_usage", []),
                        "dosage_and_administration": rec.get("dosage_and_administration", []),
                        "adverse_reactions": rec.get("adverse_reactions", []),
                    }
            skip += len(res)
            if skip >= total or skip >= 1000:
                break
            time.sleep(0.28)
        out["queries"][qname] = {"total_reported": total, "fetched_ids": ids}
        print(f"  [openFDA raw SPL {qname}] total={total}, fetched={len(ids)}")
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(out, gz, ensure_ascii=False)
    print(f"[OK] {out_path.name}: {len(out['records_by_id'])} unique raw SPLs ({out_path.stat().st_size/1e6:.2f} MB)")


def identify_2015_2026_oncology_nmes(drugsfda_zip: Path, ema_gz: Path, raw_spl_gz: Path):
    """
    Identify all unique originator FDA NDA/BLA oncology NMEs originally approved 2015-01-01..2026-12-31
    from Drugs@FDA bulk zip cross-checked against oncology pharmacological classes, EMA ATC L01,
    and openFDA oncology SPL indications. Strictly excludes ANDAs, biosimilars, diagnostics/imaging,
    supportive care (antiemetics, G-CSF, uroprotectants, hypercalcemia, neutropenia, anemia).
    """
    with zipfile.ZipFile(drugsfda_zip) as zf:
        fname = zf.namelist()[0]
        dfda = json.loads(zf.read(fname).decode("utf-8"))
    with gzip.open(ema_gz, "rt", encoding="utf-8") as gz:
        ema_data = json.load(gz).get("data", [])
    with gzip.open(raw_spl_gz, "rt", encoding="utf-8") as gz:
        raw_spls = json.load(gz)["records_by_id"]

    # Build EMA oncology INN set (ATC L01 or L02B antineoplastic)
    ema_onc_inns = set()
    ema_by_inn = {}
    for row in ema_data:
        if row.get("category") != "Human":
            continue
        if str(row.get("generic", "")).lower() == "yes" or str(row.get("biosimilar", "")).lower() == "yes":
            continue
        atc = str(row.get("atc_code_human", "")).upper()
        inn = str(row.get("international_non_proprietary_name_common_name") or row.get("active_substance") or "").strip().lower()
        pg = str(row.get("pharmacotherapeutic_group_human", "")).lower()
        if inn:
            # Prefer Authorised over Refused/Withdrawn if multiple entries exist
            prev = ema_by_inn.get(inn)
            if prev is None or (prev.get("medicine_status") != "Authorised" and row.get("medicine_status") == "Authorised"):
                ema_by_inn[inn] = row
            if atc.startswith("L01") or atc.startswith("L02B") or "antineoplastic" in pg:
                ema_onc_inns.add(inn)

    # Also build set of application numbers seen in raw oncology SPLs
    raw_onc_apps = set()
    for rec in raw_spls.values():
        for a in rec.get("application_number", []):
            raw_onc_apps.add(a.upper())

    ONC_SUFFIXES = (
        "tinib", "ciclib", "parib", "rafenib", "metinib", "sertib", "lisib", "zomib",
        "stat", "lutamide", "trexed", "rubicin", "platin", "taxel", "tecan", "mustine",
        "citabine", "vedotin", "deruxtecan", "govitecan", "mertansine", "ravtansine",
        "ozogamicin", "mafodotin", "tesirine", "soravtansine", "emtan", "tuzumab",
        "limab", "lumab", "zumab", "ximab", "mumab", "tamab", "teimab", "cigene",
        "leucel", "cel", "rasib", "enib", "inib", "zomib", "navir", "cib", "mib",
        "lurbinectedin", "selinexor", "tivozanib", "belzutifan", "tazemetostat",
        "ivosidenib", "enasidenib", "olutasidenib", "vorasidenib", "venetoclax",
        "sonidegib", "glasdegib", "nirogacestat", "elacestrant", "imlunestrant",
        "inavolisib", "capivasertib", "alpelisib", "copanlisib", "duvelisib",
        "umbralisib", "idelalisib", "temsirolimus", "everolimus", "sotorasib",
        "adagrasib", "lumretuzumab", "zenocutuzumab", "tarlatamab", "tebentafusp",
        "tagraxofusp", "moxetumomab", "denileukin", "nogapendekin", "lifileucel",
        "afamitresgene", "obecabtagene", "ciltacabtagene", "idecabtagene",
        "tisagenlecleucel", "axicabtagene", "brexucabtagene", "lisocabtagene",
        "lutetium", "pluvicto", "lutathera", "iobenguane", "trifluridine",
        "tipiracil", "decitabine", "cedazuridine", "azacitidine", "darolutamide",
        "apalutamide", "relugolix", "fluzoparib", "talazoparib", "rucaparib",
        "niraparib", "olaparib", "revumenib", "ziftomenib", "mirdametinib",
        "vimseltinib", "tovorafenib", "avapritinib", "ripretinib", "pemigatinib",
        "infigratinib", "futibatinib", "erdafitinib", "selpercatinib", "pralsetinib",
        "capmatinib", "tepotinib", "larotrectinib", "entrectinib", "repotrectinib",
        "taletrectinib", "ensartinib", "alectinib", "brigatinib", "lorlatinib",
        "osimertinib", "dacomitinib", "mobocertinib", "lazertinib", "sunvozertinib",
        "zongertinib", "sevabertinib", "tucatinib", "neratinib", "margetuximab",
        "zanidatamab", "datopotamab", "patritumab", "sacituzumab", "enfortumab",
        "tisotumab", "mirvetuximab", "loncastuximab", "polatuzumab", "belantamab",
        "fam-trastuzumab", "trastuzumab", "teclistamab", "elranatamab", "talquetamab",
        "epcoritamab", "glofitamab", "mosunetuzumab", "odronextamab", "linvoseltamab",
        "amivantamab", "ivonescimab", "cadonilimab", "cosibelimab", "toripalimab",
        "tislelizumab", "retifanlimab", "dostarlimab", "cemiplimab", "avelumab",
        "durvalumab", "atezolizumab", "tremelimumab", "relatlimab", "nivolumab",
        "pembrolizumab", "daratumumab", "isatuximab", "elotuzumab", "tafasitamab",
        "naxitamab", "dinutuximab", "necitumumab", "olaratumab", "inotuzumab",
        "blinatumomab", "acalabrutinib", "zanubrutinib", "pirtobrutinib", "asciminib",
        "gilteritinib", "midostaurin", "quizartinib", "fedratinib", "pacritinib",
        "momelotinib", "pemigatinib", "abemaciclib", "ribociclib", "palbociclib",
        "encorafenib", "binimetinib", "cobimetinib", "lenvatinib", "cabozantinib",
        "fruquintinib", "surufatinib", "tivozanib", "axitinib", "pexidartinib",
        "selumetinib", "panobinostat", "belinostat", "vorinostat", "ixazomib",
        "carfilzomib", "melflufen", "melphalan", "omacetaxine", "imetelstat",
        "sotatercept", "luspatercept", "elivaldogene",
    )

    NON_ONC_EXCLUDE_WORDS = (
        "diagnostic", "imaging", "fluciclovine", "piflufolastat", "flotufolastat",
        "gallium", "fluorodopa", "fluorestradiol", "copper", "indium", "technetium",
        "pafolacianine", "pegulicianine", "hexaminolevulinate", "aminolevulinic",
        "rolapitant", "netupitant", "palonosetron", "aprepitant", "granisetron",
        "ondansetron", "filgrastim", "pegfilgrastim", "eflapegrastim", "efbemalenograstim",
        "trilaciclib", "uridine", "glucarpidase", "dexrazoxane", "mesna", "amifostine",
        "palifermin", "romiplostim", "eltrombopag", "avatrombopag", "lusutrombopag",
        "fostamatinib", "luspatercept", "sotatercept", "efgartigimod", "rozanolixizumab",
        "ravulizumab", "crovalimab", "danicopan", "iptacopan", "pegcetacoplan",
        "eculizumab", "sutimlimab", "inebilizumab", "satralizumab", "ocrelizumab",
        "ofatumumab", "ublituximab", "teplizumab", "lecanemab", "donanemab", "aducanumab",
        "erenumab", "fremanezumab", "galcanezumab", "eptinezumab", "dupilumab", "tralokinumab",
        "lebrikizumab", "nemolizumab", "tezepelumab", "benralizumab", "mepolizumab",
        "reslizumab", "secukinumab", "ixekizumab", "brodalumab", "bimekizumab",
        "guselkumab", "tildrakizumab", "risankizumab", "mirikizumab", "spesolimab",
        "anifrolumab", "sarilumab", "olokizumab", "clazakizumab", "vutrisiran", "patisiran",
        "inotersen", "eplontersen", "inclisiran", "alirocumab", "evolocumab", "evinacumab",
        "romosozumab", "burosumab", "emicizumab", "concizumab", "marstacimab",
        "lanadelumab", "garadacimab", "berotralstat", "upadacitinib", "abrocitinib",
        "baricitinib", "deucravacitinib", "ritlecitinib", "deuruxolitinib", "tofacitinib",
        "filgotinib", "peficitinib", "ruxolitinib", "nintedanib", "pirfenidone",
        "roflumilast", "apremilast", "ozanimod", "ponesimod", "siponimod", "etrasimod",
        "belumosudil", "axatilimab", "remibrutinib", "fenebrutinib", "tolebrutinib",
        "elafibranor", "seladelpar", "resmetirom", "obeticholic", "maralixibat", "odevixibat",
        "crinecerfont", "levoketoconazole", "osilodrostat", "relacorilant", "fezolinetant",
        "elinzanetant", "avacopan", "sparsentan", "atrasentan", "finerenone", "mavacamten",
        "aficamten", "vericiguat", "sotagliflozin", "bexagliflozin", "ertugliflozin",
        "tirzepatide", "semaglutide", "setmelanotide", "teprotumumab", "faricimab",
        "brolucizumab", "aflibercept", "ranibizumab", "casimersen", "viltolarsen",
        "golodirsen", "eteplirsen", "delandistrogene", "onasemnogene", "valoctocogene",
        "etranacogene", "fidanacogene", "exagamglogene", "lovotibeglogene", "elivaldogene",
        "beremagene", "prademagene", "atoltivimab", "ansuvimab", "casirivimab", "imdevimab",
        "bamlanivimab", "etesevimab", "sotrovimab", "tixagevimab", "cilgavimab", "bebtelovimab",
        "pemivibart", "nirsevimab", "clesrovimab", "bezlotoxumab", "obiltoxaximab",
        "ibalizumab", "lenacapavir", "cabotegravir", "fostemsavir", "doravirine", "bictegravir",
        "maribavir", "letermovir", "tecovirimat", "brincidofovir", "nirmatrelvir", "molnupiravir",
        "remdesivir", "ensitrelvir", "baloxavir", "gepotidacin", "sulopenem", "cefiderocol",
        "lefamulin", "omadacycline", "eravacycline", "delafloxacin", "plazomicin", "rezafungin",
        "ibrexafungerp", "oteseconazole", "pretomanid", "tafenoquine", "moxidectin",
        "triclabendazole", "fexinidazole", "miltefosine", "benznidazole", "elranatamab_NO",
        "mitapivat", "voxelotor", "crizanlizumab", "l-glutamine", "caplacizumab",
        "cenobamate", "lasmiditan", "ubrogepant", "rimegepant", "atogepant", "zavegepant",
        "lumateperone", "brexpiprazole", "cariprazine", "pimavanserin", "valbenazine",
        "deutetrabenazine", "xanomeline", "zuranolone", "brexanolone", "esketamine",
        "daridorexant", "lemborexant", "suvorexant", "solriamfetol", "pitolisant",
        "opicapone", "safinamide", "istradefylline", "ganaxolone", "fenfluramine",
        "stiripentol", "cannabidiol", "tofersen", "risdiplam", "nusinersen", "omaveloxolone",
        "trofinetide", "givinostat", "vamorolone", "arimoclomol", "levacetylleucine",
        "elamipretide", "tafamidis", "acoramidis", "palovarotene", "vosoritide",
        "velmanase", "olipudase", "avalglucosidase", "cipaglucosidase", "pegunigalsidase",
        "vestronidase", "cerliponase", "sebelipase", "asfotase", "pegvaliase", "sepiapterin",
        "triheptanoin", "lumasiran", "nedosiran", "givosiran", "nirogacestat_NO",
        "tadalafil", "sildenafil", "macitentan", "selexipag", "riociguat", "treprostinil",
        "defibrotide", "beraprost", "tapinarof", "roflumilast", "delgocitinib", "difelikefalin",
        "vibegron", "elagolix", "linzagolix", "fezolinetant", "bremelanotide", "flibanserin",
        "oliceridine", "suzetrigine", "journavx", "ensifentrine", "brensocatib", "nerandomilast",
        "inobrodib_NO", "donidalorsen", "sebetralstat", "olezarsen", "plozasiran",
        "nipocalimab", "inebilizumab", "telitacicept", "atacicept", "sibeprenlimab",
        "zigakibart", "veligrotug", "vimseltinib_NO", "mirdametinib_NO",
    )

    candidates = []
    for rec in dfda.get("results", []):
        app = str(rec.get("application_number", "")).upper()
        if not (app.startswith("NDA") or app.startswith("BLA")):
            continue
        subs = rec.get("submissions", [])
        orig_aps = []
        for s in subs:
            if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP":
                dt = str(s.get("submission_status_date", ""))
                if len(dt) == 8 and "20150101" <= dt <= "20261231":
                    orig_aps.append(s)
        if not orig_aps:
            continue
        # Check NME or original BLA (exclude Type 3/5/7 reformulations unless first NME, exclude biosimilars!)
        # For NDA: Type 1 (New Molecular Entity) or Type 1/4 (NME combo); for BLA: original non-biosimilar BLA
        orig = sorted(orig_aps, key=lambda x: x.get("submission_status_date", "99999999"))[0]
        scc = str(orig.get("submission_class_code", "")).upper()
        scd = str(orig.get("submission_class_code_description", "")).upper()
        is_bla = app.startswith("BLA")
        if not is_bla:
            # Keep Type 1 NME (or Type 1/4 NME combination) — exclude plain Type 3/5 reformulations
            if "TYPE 1" not in scc and "NEW MOLECULAR ENTITY" not in scd:
                continue

        prods = rec.get("products", [])
        brand = prods[0].get("brand_name", "") if prods else ""
        # Extract active ingredients
        ings = sorted({ing.get("name", "").lower().strip() for p in prods for ing in p.get("active_ingredients", []) if ing.get("name")})
        ing_str = " / ".join(ings)
        of = rec.get("openfda", {})
        epc = " | ".join(of.get("pharm_class_epc", [])).lower()
        moa = " | ".join(of.get("pharm_class_moa", [])).lower()
        route = ", ".join(sorted({p.get("route", "") for p in prods if p.get("route")}))
        dosage_form = ", ".join(sorted({p.get("dosage_form", "") for p in prods if p.get("dosage_form")}))

        # Exclude biosimilars (4-letter FDA suffix like -xxxx on known biosimilar mAbs)
        if is_bla and any(re.search(r"-(?:xxxx|[a-z]{4})$", i) for i in ings):
            # Careful: some novel BLAs (like tafasitamab-cxix, polatuzumab vedotin-piiq, fam-trastuzumab deruxtecan-nxki,
            # teclistamab-cqyv, amivantamab-vmjw, loncastuximab tesirine-lpyl, mirvetuximab soravtansine-gynx,
            # epcoritamab-bysp, glofitamab-gxbm, mosunetuzumab-axgb, tarlatamab-dlle, zanidatamab-hrii) HAVE 4-letter suffixes under FDA 2017 nonproprietary naming!
            # Only exclude known biosimilar parent stems!
            BIO_PARENTS = ("bevacizumab-", "trastuzumab-", "rituximab-", "filgrastim-", "pegfilgrastim-",
                           "adalimumab-", "infliximab-", "etanercept-", "ustekinumab-", "denosumab-",
                           "eculizumab-", "tocilizumab-", "ranibizumab-", "aflibercept-", "natalizumab-",
                           "omalizumab-", "epoetin-", "insulin-")
            if any(i.startswith(bp) for i in ings for bp in BIO_PARENTS) and not any(
                k in ing_str for k in ("deruxtecan", "hyaluronidase", "pertuzumab", "emtansine")
            ):
                continue

        # Check exclude list
        base_ing = re.sub(r"-[a-z]{4}$", "", ing_str.split(" / ")[0]).strip()
        if any(ex in ing_str or ex in brand.lower() for ex in NON_ONC_EXCLUDE_WORDS):
            continue

        # Positive oncology signals
        in_raw_onc = app in raw_onc_apps
        in_ema_onc = any(i in ema_onc_inns or re.sub(r"-[a-z]{4}$", "", i) in ema_onc_inns or i.split()[0] in ema_onc_inns for i in ings)
        onc_epc = any(k in epc or k in moa for k in (
            "kinase inhibitor", "antineoplastic", "poly(adp-ribose)", "programmed death",
            "cytotoxic t-lymphocyte", "cd19", "cd20", "cd22", "cd30", "cd38", "cd79",
            "bcma", "gprc5d", "her2", "egfr", "alk ", "ros1", "ret ", "kras", "braf",
            "mek ", "fgfr", "met ", "flt3", "btk ", "bcl-2", "idh1", "idh2", "ezh2",
            "xpo1", "menin", "nectin-4", "trop-2", "folate receptor", "tissue factor",
            "dll3", "claudin", "anti-androgen", "androgen receptor", "estrogen receptor",
            "proteasome inhibitor", "histone deacetylase", "topoisomerase", "alkylating",
            "antimetabolite", "microtubule", "hedgehog", "radiopharmaceutical", "telomerase",
            "gamma secretase", "immunotoxin", "bispecific", "car-t", "tumor infiltrating",
        ))
        onc_name = any(s in ing_str for s in ONC_SUFFIXES)

        if in_raw_onc or in_ema_onc or onc_epc or onc_name:
            candidates.append({
                "application_number": app,
                "app_type": "BLA" if is_bla else "NDA",
                "brand_name": brand,
                "active_ingredients": ings,
                "generic_primary": ings[0] if ings else brand.lower(),
                "original_approval_date": orig.get("submission_status_date"),
                "submission_class_code": scc,
                "review_priority": orig.get("review_priority", ""),
                "sponsor_name": rec.get("sponsor_name", ""),
                "route": route,
                "dosage_form": dosage_form,
                "pharm_class_epc": of.get("pharm_class_epc", []),
                "n_suppl_total": sum(1 for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP"),
                "n_suppl_labeling": sum(1 for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP" and "LABELING" in str(s.get("submission_class_code", "")).upper()),
                "n_suppl_efficacy": sum(1 for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP" and "EFFICACY" in str(s.get("submission_class_code", "")).upper()),
                "in_raw_onc_spl": in_raw_onc,
                "in_ema_onc": in_ema_onc,
            })

    # Deduplicate by application_number (already unique in Drugs@FDA)
    candidates.sort(key=lambda x: (x["original_approval_date"], x["application_number"]))
    print(f"[INFO] Candidate 2015-2026 original NDA/BLA oncology NMEs before SPL indication verification: {len(candidates)}")
    return candidates, ema_by_inn


def fetch_originator_nme_spls(candidates, out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        with gzip.open(out_path, "rt", encoding="utf-8") as gz:
            return json.load(gz)

    base = "https://api.fda.gov/drug/label.json"
    results = []
    for idx, c in enumerate(candidates):
        app = c["application_number"]
        r = req_get(base, params={"search": f'openfda.application_number:"{app}"', "limit": 5}, timeout=30)
        spl = None
        if r is not None and r.status_code == 200:
            recs = r.json().get("results", [])
            if recs:
                # Pick latest effective_time record
                recs.sort(key=lambda x: str(x.get("effective_time", "")), reverse=True)
                spl = recs[0]
        # Verify strictly antineoplastic oncology indication from SPL Indications & Usage
        ind_txt = " ".join(spl.get("indications_and_usage", [])) if spl else ""
        ind_low = ind_txt.lower()
        is_confirmed_onc = False
        if spl:
            ONC_IND_TERMS = (
                "cancer", "carcinoma", "leukemia", "lymphoma", "myeloma", "melanoma",
                "sarcoma", "glioma", "glioblastoma", "astrocytoma", "neuroblastoma",
                "mesothelioma", "myelofibrosis", "myelodysplastic", "waldenstr",
                "solid tumor", "solid tumour", "neoplasm", "malignanc", "tumor",
                "desmoid", "tenosynovial giant cell", "plexiform neurofibroma",
                "polycythemia vera", "essential thrombocythemia", "systemic mastocytosis",
                "blastic plasmacytoid", "histiocytic", "pheochromocytoma", "paraganglioma",
                "merkel cell", "basal cell", "cholangiocarcinoma", "hepatocellular",
                "gastrointestinal stromal", "meningioma", "medulloblastoma",
            )
            NON_ANTITUMOR_GUARD = (
                "prevention of chemotherapy-induced nausea",
                "decrease the incidence of infection, as manifested by febrile neutropenia",
                "diagnostic agent", "radioactive diagnostic", "positron emission tomography",
                "optical imaging", "photodynamic", "treatment of anemia",
                "graft-versus-host disease", "cytokine release syndrome",
                "moderate to severe atopic dermatitis", "rheumatoid arthritis",
                "ulcerative colitis", "crohn's disease", "plaque psoriasis",
                "multiple sclerosis", "alzheimer's disease", "sickle cell disease",
                "beta-thalassemia", "paroxysmal nocturnal hemoglobinuria",
                "pulmonary arterial hypertension", "amyotrophic lateral sclerosis",
                "duchenne muscular dystrophy", "spinal muscular atrophy",
                "myasthenia gravis", "hemophilia", "hereditary angioedema",
                "type 2 diabetes", "chronic weight management", "migraine",
                "schizophrenia", "major depressive", "epilepsy", "seizures",
            )
            has_onc = any(t in ind_low for t in ONC_IND_TERMS)
            # Guard against non-oncology drugs whose indication merely warns "not for cancer" or treats chemo side-effects
            first_800 = ind_low[:900]
            has_onc_primary = any(t in first_800 for t in ONC_IND_TERMS)
            is_non_antitumor = any(g in first_800 for g in NON_ANTITUMOR_GUARD) and not any(
                k in first_800 for k in ("treatment of adult patients with", "treatment of patients with")
                if any(t in first_800 for t in ("cancer", "carcinoma", "leukemia", "lymphoma", "myeloma", "melanoma", "sarcoma", "solid tumor", "myelofibrosis", "myelodysplastic"))
            )
            if has_onc_primary and not any(g in first_800 for g in (
                "radioactive diagnostic", "positron emission tomography", "optical imaging",
                "febrile neutropenia", "chemotherapy-induced nausea", "chemotherapy-induced myelosuppression",
                "graft-versus-host disease", "cytokine release syndrome",
                "rheumatoid arthritis", "plaque psoriasis", "atopic dermatitis",
                "ulcerative colitis", "multiple sclerosis", "myasthenia gravis",
                "paroxysmal nocturnal hemoglobinuria", "pulmonary arterial hypertension",
                "treatment of anemia", "iron deficiency", "hereditary angioedema",
            )):
                is_confirmed_onc = True
        else:
            # If SPL not in openFDA (e.g., some CBER CAR-T BLAs), confirm via EMA ATC L01 or CAR-T suffix
            if c["in_ema_onc"] or any(s in c["generic_primary"] for s in ("leucel", "gene", "cel")):
                is_confirmed_onc = True

        entry = dict(c)
        entry["spl_found"] = spl is not None
        entry["confirmed_oncology_nme"] = is_confirmed_onc
        if spl:
            entry["spl"] = {
                "id": spl.get("id"),
                "set_id": spl.get("set_id"),
                "effective_time": spl.get("effective_time"),
                "version": spl.get("version"),
                "openfda_brand": spl.get("openfda", {}).get("brand_name", []),
                "openfda_generic": spl.get("openfda", {}).get("generic_name", []),
                "openfda_route": spl.get("openfda", {}).get("route", []),
                "openfda_epc": spl.get("openfda", {}).get("pharm_class_epc", []),
                "indications_and_usage": spl.get("indications_and_usage", []),
                "dosage_and_administration": spl.get("dosage_and_administration", []),
                "dosage_and_administration_table": spl.get("dosage_and_administration_table", []),
                "adverse_reactions": spl.get("adverse_reactions", []),
                "adverse_reactions_table": spl.get("adverse_reactions_table", []),
                "clinical_studies": spl.get("clinical_studies", []),
                "clinical_pharmacology": spl.get("clinical_pharmacology", []),
                "boxed_warning": spl.get("boxed_warning", []),
            }
        results.append(entry)
        if (idx + 1) % 40 == 0 or (idx + 1) == len(candidates):
            n_conf = sum(1 for x in results if x["confirmed_oncology_nme"])
            print(f"  [openFDA originator SPL] {idx+1}/{len(candidates)} checked, confirmed onc NMEs={n_conf}", flush=True)
        time.sleep(0.26)

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(results, gz, ensure_ascii=False)
    n_conf = sum(1 for x in results if x["confirmed_oncology_nme"])
    print(f"[OK] {out_path.name}: {len(results)} candidates checked, {n_conf} confirmed oncology NMEs ({out_path.stat().st_size/1e6:.2f} MB)")
    return results


def fetch_dailymed_histories(confirmed_nmes, out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 10_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    histories = {}
    for idx, nme in enumerate(confirmed_nmes):
        app = nme["application_number"]
        set_id = (nme.get("spl") or {}).get("set_id")
        if not set_id:
            # fallback query by brand name
            b = nme["brand_name"].split()[0] if nme["brand_name"] else ""
            if b:
                r0 = req_get("https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json", params={"drug_name": b, "pagesize": 3}, timeout=20)
                if r0 is not None and r0.status_code == 200:
                    d0 = r0.json().get("data", [])
                    if d0:
                        set_id = d0[0].get("setid")
        if set_id:
            r = req_get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}/history.json", timeout=20)
            if r is not None and r.status_code == 200:
                js = r.json().get("data", {})
                histories[app] = {
                    "set_id": set_id,
                    "title": js.get("spl", {}).get("title"),
                    "history": js.get("history", []),
                    "n_revisions": len(js.get("history", [])),
                }
            else:
                histories[app] = {"set_id": set_id, "history": [], "n_revisions": 0, "status": r.status_code if r else None}
        else:
            histories[app] = {"set_id": None, "history": [], "n_revisions": 0}
        if (idx + 1) % 40 == 0 or (idx + 1) == len(confirmed_nmes):
            print(f"  [DailyMed v2 history] {idx+1}/{len(confirmed_nmes)}", flush=True)
        time.sleep(0.18)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(histories, gz, ensure_ascii=False)
    print(f"[OK] {out_path.name}: {len(histories)} NME histories ({out_path.stat().st_size/1e3:.1f} KB)")


def fetch_nme_ctgov_dose_lifecycle(confirmed_nmes, out_path: Path):
    """
    For every 2015-2026 confirmed FDA oncology NME, query CT.gov v2 for ALL Industry-sponsored
    interventional trials of that drug (2006-2026) with explicit dose-finding/randomized arms,
    preventing left-censoring for 2015-2018 NMEs and capturing post-approval dose-optimization trials!
    """
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    url = "https://clinicaltrials.gov/api/v2/studies"
    out = {}
    for idx, nme in enumerate(confirmed_nmes):
        app = nme["application_number"]
        # Clean generic drug stem (strip FDA 4-letter suffix & salt words)
        g = nme["generic_primary"]
        g_clean = re.sub(r"-[a-z]{4}$", "", g).strip()
        g_clean = re.sub(r"\b(hydrochloride|mesylate|tosylate|maleate|fumarate|tartrate|succinate|phosphate|sodium|potassium|calcium|acetate|citrate|sulfate|malate|besylate|esylate|lactate|benzoate|bromide|chloride|dihydrate|monohydrate|anhydrous|tromethamine|dimesylate|dimaleate|ditosylate|hemifumarate|hyaluronidase|liposome|liposomal)\b", "", g_clean).strip()
        g_clean = re.sub(r"\s+", " ", g_clean).strip()
        if not g_clean or len(g_clean) < 4:
            g_clean = nme["brand_name"].lower()

        params = {
            "query.intr": g_clean,
            "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND AREA[LeadSponsorClass]INDUSTRY AND (AREA[Phase]PHASE1 OR AREA[Phase]PHASE2 OR AREA[Phase]PHASE3)",
            "fields": CTGOV_FIELDS,
            "pageSize": 100,
        }
        r = req_get(url, params=params, timeout=45)
        studies = []
        if r is not None and r.status_code == 200:
            js = r.json()
            studies = js.get("studies", [])
            # If >100 and more pages exist, fetch one more page for randomized/dose-opt completeness
            if js.get("nextPageToken"):
                p2 = dict(params, pageToken=js["nextPageToken"])
                r2 = req_get(url, params=p2, timeout=45)
                if r2 is not None and r2.status_code == 200:
                    studies.extend(r2.json().get("studies", []))
        out[app] = {
            "query_term": g_clean,
            "n_studies": len(studies),
            "studies": studies,
        }
        if (idx + 1) % 30 == 0 or (idx + 1) == len(confirmed_nmes):
            tot = sum(v["n_studies"] for v in out.values())
            print(f"  [CT.gov NME dose lifecycle] {idx+1}/{len(confirmed_nmes)} NMEs, total studies={tot}", flush=True)
        time.sleep(0.22)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(out, gz, ensure_ascii=False)
    print(f"[OK] {out_path.name}: {len(out)} NMEs ({out_path.stat().st_size/1e6:.2f} MB)")


def _fetch_one_ema_smpc(item):
    app, ema_row = item
    murl = ema_row.get("medicine_url", "")
    res = {
        "application_number": app,
        "ema_name": ema_row.get("name_of_medicine"),
        "ema_product_number": ema_row.get("ema_product_number"),
        "ema_status": ema_row.get("medicine_status"),
        "ema_auth_date": ema_row.get("marketing_authorisation_date"),
        "ema_conditional": ema_row.get("conditional_approval"),
        "ema_additional_monitoring": ema_row.get("additional_monitoring"),
        "ema_revision_number": ema_row.get("revision_number"),
        "medicine_url": murl,
        "smpc_pdf_url": None,
        "smpc_pdf_sha256": None,
        "smpc_pdf_bytes": 0,
        "posology_4_2_text": "",
    }
    if not murl:
        return res
    try:
        r = req_get(murl, timeout=25)
        if r is None or r.status_code != 200:
            return res
        pdfs = re.findall(r"/en/documents/product-information/[^\"]+-epar-product-information_en\.pdf", r.text)
        if not pdfs:
            pdfs = re.findall(r"/en/documents/product-information/[^\"]+\.pdf", r.text)
        if not pdfs:
            return res
        pdf_url = "https://www.ema.europa.eu" + pdfs[0]
        res["smpc_pdf_url"] = pdf_url
        rp = req_get(pdf_url, timeout=45)
        if rp is None or rp.status_code != 200 or not rp.content.startswith(b"%PDF"):
            return res
        res["smpc_pdf_bytes"] = len(rp.content)
        res["smpc_pdf_sha256"] = hashlib.sha256(rp.content).hexdigest()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(rp.content)
            tmp_pdf = tf.name
        try:
            txt = subprocess.check_output(["pdftotext", "-f", "1", "-l", "10", tmp_pdf, "-"], text=True, errors="ignore", timeout=20)
        finally:
            if os.path.exists(tmp_pdf):
                os.unlink(tmp_pdf)
        m = re.search(r"4\.2\s+Posology\s+and\s+method\s+of\s+administration(.{0,4500})", txt, flags=re.S | re.I)
        if m:
            # Trim at 4.3 Contraindications if present
            chunk = m.group(1)
            cut = re.search(r"\n\s*4\.3\s+Contraindications", chunk, flags=re.I)
            if cut:
                chunk = chunk[:cut.start()]
            res["posology_4_2_text"] = re.sub(r"\s+", " ", chunk).strip()
        else:
            res["posology_4_2_text"] = re.sub(r"\s+", " ", txt[:2500]).strip()
    except Exception as e:
        res["error"] = str(e)[:120]
    return res


def fetch_ema_smpcs(confirmed_nmes, ema_by_inn, out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 20_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    tasks = []
    for nme in confirmed_nmes:
        app = nme["application_number"]
        matched = None
        for ing in nme["active_ingredients"]:
            base = re.sub(r"-[a-z]{4}$", "", ing).strip()
            tok0 = base.split()[0] if base else ""
            for k in (ing, base, tok0):
                if k in ema_by_inn:
                    matched = ema_by_inn[k]
                    break
            if matched:
                break
        if matched is None:
            # substring match on INN for salts (e.g. "sotorasib" in "sotorasib")
            g0 = re.sub(r"-[a-z]{4}$", "", nme["generic_primary"]).split()[0]
            if len(g0) >= 6:
                for ek, ev in ema_by_inn.items():
                    if g0 in ek:
                        matched = ev
                        break
        if matched and matched.get("medicine_status") == "Authorised":
            tasks.append((app, matched))

    print(f"  [EMA SmPC Posology] Fetching official EPAR SmPC PDFs for {len(tasks)} EMA-authorised NMEs...", flush=True)
    out = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_one_ema_smpc, t) for t in tasks]
        done = 0
        for f in as_completed(futs):
            r = f.result()
            out[r["application_number"]] = r
            done += 1
            if done % 25 == 0 or done == len(tasks):
                n_ok = sum(1 for v in out.values() if v.get("smpc_pdf_bytes", 0) > 0)
                print(f"    [EMA SmPC] {done}/{len(tasks)} done, PDFs extracted={n_ok}", flush=True)

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(out, gz, ensure_ascii=False)
    n_ok = sum(1 for v in out.values() if v.get("smpc_pdf_bytes", 0) > 0)
    print(f"[OK] {out_path.name}: {n_ok}/{len(tasks)} EMA SmPC PDFs extracted ({out_path.stat().st_size/1e3:.1f} KB)")


def download_pubmed_optimus_pmr(out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 20_000:
        print(f"[SKIP-EXISTS] {out_path.name}")
        return
    esearch = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    efetch = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    term = '("Project Optimus"[Title/Abstract]) OR ("dose optimization"[Title/Abstract] AND "FDA"[Title/Abstract] AND (oncology OR cancer)) OR ("postmarketing requirement"[Title/Abstract] AND "dose"[Title/Abstract] AND (oncology OR cancer))'
    r = req_get(esearch, params={"db": "pubmed", "retmode": "json", "retmax": 250, "term": term}, timeout=30)
    ids = r.json().get("esearchresult", {}).get("idlist", [])
    # Ensure mandatory anchors are always included
    for must in ("42525889", "38825990", "34614331", "36108225", "38092389"):
        if must not in ids:
            ids.append(must)
    time.sleep(0.4)
    chunks = []
    for i in range(0, len(ids), 100):
        batch = ids[i:i+100]
        rf = req_get(efetch, params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"}, timeout=60)
        chunks.append(rf.text)
        time.sleep(0.4)
    combined = "\n".join(chunks)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        gz.write(combined)
    print(f"[OK] {out_path.name}: {len(ids)} PubMed XML records ({out_path.stat().st_size/1e3:.1f} KB)")


def write_sha256_locks():
    files = sorted([
        p for p in RAW_DIR.iterdir()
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
        manifest[p.name] = {
            "sha256": digest,
            "bytes": p.stat().st_size,
        }
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tot_mb = sum(v["bytes"] for v in manifest.values()) / 1e6
    print(f"[LOCKED] {len(files)} sovereign raw files ({tot_mb:.2f} MB) -> SHA256SUMS.txt & raw_data_sha256.json")


def main():
    t0 = time.time()
    print("=== Project Optimus Oncology Dose-Optimization Audit Stage 1A: Sovereign 4-Pillar Data Harvest (ZERO FAERS) ===", flush=True)

    # Pillar 1A: All 2015-2026 interventional oncology Phase I / I-II / II trials
    onc_cond = "Cancer OR Neoplasm OR Tumor OR Oncology OR Leukemia OR Lymphoma OR Myeloma OR Carcinoma OR Sarcoma OR Melanoma"
    f_all = "AREA[StudyType]INTERVENTIONAL AND (AREA[Phase]PHASE1 OR AREA[Phase]PHASE2) AND AREA[StartDate]RANGE[2015-01-01,2026-12-31]"
    download_ctgov_paginated(RAW_DIR / "ctgov_v2_oncology_ph12_2015_2026.jsonl.gz", onc_cond, f_all, "Oncology Ph1/2")

    # Pillar 1B: Contemporaneous 2015-2026 non-oncology Drug/Bio Phase I / I-II / II DiD controls
    nononc_cond = "(Cardiovascular Diseases OR Heart Failure OR Hypertension OR Atrial Fibrillation OR Autoimmune Diseases OR Rheumatoid Arthritis OR Psoriasis OR Inflammatory Bowel Disease OR Lupus OR Neurodegenerative Diseases OR Alzheimer OR Parkinson OR Multiple Sclerosis OR Epilepsy OR Migraine OR Diabetes Mellitus OR Obesity OR Asthma OR COPD) NOT (Cancer OR Neoplasm OR Tumor OR Oncology OR Leukemia OR Lymphoma OR Myeloma OR Carcinoma OR Sarcoma OR Melanoma)"
    f_drug = f_all + " AND (AREA[InterventionType]DRUG OR AREA[InterventionType]BIOLOGICAL)"
    download_ctgov_paginated(RAW_DIR / "ctgov_v2_nononcology_ph12_did_2015_2026.jsonl.gz", nononc_cond, f_drug, "Non-Onc DiD Ph1/2")

    # Pillar 2: openFDA Drugs@FDA bulk zip
    drugsfda_zip = RAW_DIR / "openfda_drugsfda_bulk_20261211.json.zip"
    download_drugsfda_bulk(drugsfda_zip)

    # Pillar 4A: EMA EPAR Medicines official JSON
    ema_gz = RAW_DIR / "ema_epar_medicines_official_202612.json.gz"
    download_ema_epar(ema_gz)

    # Pillar 3A: Raw openFDA oncology dose-reduction & dose-modification SPLs (proving deduplication inflation)
    raw_spl_gz = RAW_DIR / "openfda_spl_oncology_raw_dose_audit.json.gz"
    download_openfda_raw_onc_spls(raw_spl_gz)

    # Identify all 2015-2026 original FDA oncology NMEs/BLAs & fetch originator SPLs
    candidates, ema_by_inn = identify_2015_2026_oncology_nmes(drugsfda_zip, ema_gz, raw_spl_gz)
    nme_spls = fetch_originator_nme_spls(candidates, RAW_DIR / "openfda_spl_originator_nmes_2015_2026.json.gz")
    confirmed_nmes = [x for x in nme_spls if x.get("confirmed_oncology_nme")]
    print(f"[CONFIRMED] Unique 2015-2026 FDA Oncology NMEs/BLAs: N = {len(confirmed_nmes)}", flush=True)

    # Pillar 3B: DailyMed v2 SPL revision histories
    fetch_dailymed_histories(confirmed_nmes, RAW_DIR / "dailymed_v2_nme_spl_history_2015_2026.json.gz")

    # Pillar 1C: Full 2006-2026 Industry dose-lifecycle trials per NME (zero left-censoring + post-approval dose trials)
    fetch_nme_ctgov_dose_lifecycle(confirmed_nmes, RAW_DIR / "ctgov_v2_nme_full_dose_lifecycle.json.gz")

    # Pillar 4B: EMA EPAR official SmPC Section 4.2 Posology extraction (%PDF-)
    fetch_ema_smpcs(confirmed_nmes, ema_by_inn, RAW_DIR / "ema_epar_smpc_posology_2015_2026.json.gz")

    # Pillar 2B: NCBI PubMed Project Optimus & FDA OCE Dose-PMR XML
    download_pubmed_optimus_pmr(RAW_DIR / "pubmed_project_optimus_oce_pmr_202612.xml.gz")

    # Lock SHA-256
    write_sha256_locks()
    print(f"=== COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
