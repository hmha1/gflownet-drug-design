from __future__ import annotations
from pathlib import Path
import os
import sys
PROJECT_ROOT = Path(os.environ.get("GFN_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))




from pathlib import Path
import json
import hashlib
import time
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

PROJECT_DIR = PROJECT_ROOT
INPUT_CSV = PROJECT_DIR / "outputs" / "docking" / "docking_candidates_p070_HBD5_HBA10.csv"
if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Missing docking candidates: {INPUT_CSV}")

OUTPUT_DIR = PROJECT_DIR / "outputs" / "similarity_pubchem_pubmed"
CACHE_DIR = OUTPUT_DIR / "cache"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Similarity settings.
PUBCHEM_THRESHOLD = 80
RDKIT_TANIMOTO_THRESHOLD = 0.80
RDKIT_RADIUS = 2
RDKIT_FP_SIZE = 2048
REQUIRE_RDKIT_THRESHOLD = True
MAX_PUBCHEM_RECORDS_PER_QUERY = 200
MAX_HITS_PER_QUERY_AFTER_RDKIT = 100

# Runtime settings.
TEST_MODE = False
TEST_N = 3
NCBI_EMAIL = ""
REQUEST_INTERVAL_SECONDS = 0.36
MAX_RETRIES = 5

print("Project:", PROJECT_DIR)
print("Input:", INPUT_CSV)
print("Output:", OUTPUT_DIR)



candidates = pd.read_csv(INPUT_CSV)

def first_existing_column(frame, names):
    lookup = {c.lower(): c for c in frame.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None

smiles_col = first_existing_column(
    candidates,
    ["smiles", "canonical_smiles", "generated_smiles", "mol_smiles"]
)
if smiles_col is None:
    raise ValueError(f"No SMILES column found. Available columns: {list(candidates.columns)}")

id_col = first_existing_column(
    candidates,
    ["candidate_id", "molecule_id", "ligand_id", "sample_id", "trajectory_id", "id"]
)
if id_col is None:
    candidates = candidates.reset_index(drop=True)
    candidates.insert(0, "candidate_id", [f"GFN_{i+1:04d}" for i in range(len(candidates))])
    id_col = "candidate_id"

# Keep only parseable query structures.
candidates["_query_mol"] = candidates[smiles_col].astype(str).map(Chem.MolFromSmiles)
invalid = candidates[candidates["_query_mol"].isna()]
if len(invalid):
    print(f"Warning: {len(invalid)} query SMILES could not be parsed and will be skipped.")
candidates = candidates[candidates["_query_mol"].notna()].copy()

if TEST_MODE:
    candidates = candidates.head(TEST_N).copy()

print(f"Loaded {len(candidates)} query molecules.")
print(candidates.drop(columns=["_query_mol"]).head())



session = requests.Session()
user_agent = "GFlowNet-AChE-BACE1-similarity/1.0"
if NCBI_EMAIL:
    user_agent += f" ({NCBI_EMAIL})"
session.headers.update({"User-Agent": user_agent})

_last_request_time = 0.0
failures = []

def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)

def _cache_path(method, url, params=None, data=None):
    payload = json.dumps(
        {"method": method, "url": url, "params": _jsonable(params), "data": _jsonable(data)},
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"

def cached_request_json(method, url, params=None, data=None, allow_404_empty=True):
    global _last_request_time
    cache_file = _cache_path(method, url, params=params, data=data)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    for attempt in range(MAX_RETRIES):
        elapsed = time.time() - _last_request_time
        if elapsed < REQUEST_INTERVAL_SECONDS:
            time.sleep(REQUEST_INTERVAL_SECONDS - elapsed)

        try:
            response = session.request(method, url, params=params, data=data, timeout=90)
            _last_request_time = time.time()

            if response.status_code == 404 and allow_404_empty:
                payload = {}
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
                return payload

            if response.status_code == 429 or 500 <= response.status_code < 600:
                wait = (2 ** attempt) + random.random()
                print(f"Retryable HTTP {response.status_code}; waiting {wait:.1f}s")
                time.sleep(wait)
                continue

            response.raise_for_status()
            payload = response.json()
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
            return payload

        except (requests.RequestException, ValueError) as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = (2 ** attempt) + random.random()
            print(f"Request failed ({exc}); waiting {wait:.1f}s")
            time.sleep(wait)

    raise RuntimeError("Request failed after all retries.")

def chunked(values, size):
    values = list(values)
    for i in range(0, len(values), size):
        yield values[i:i + size]



PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

def pubchem_similar_cids(smiles):
    url = f"{PUBCHEM_BASE}/compound/fastsimilarity_2d/smiles/cids/JSON"
    payload = cached_request_json(
        "POST",
        url,
        params={
            "Threshold": PUBCHEM_THRESHOLD,
            "MaxRecords": MAX_PUBCHEM_RECORDS_PER_QUERY,
        },
        data={"smiles": smiles},
    )
    return [int(cid) for cid in payload.get("IdentifierList", {}).get("CID", [])]

similarity_map = {}
for _, row in tqdm(candidates.iterrows(), total=len(candidates), desc="PubChem similarity"):
    query_id = str(row[id_col])
    try:
        similarity_map[query_id] = pubchem_similar_cids(str(row[smiles_col]))
    except Exception as exc:
        failures.append({"stage": "similarity", "query_id": query_id, "error": repr(exc)})
        similarity_map[query_id] = []

(OUTPUT_DIR / "similarity_cid_map.json").write_text(
    json.dumps(similarity_map, indent=2), encoding="utf-8"
)
all_cids = sorted({cid for cids in similarity_map.values() for cid in cids})
print(f"Unique PubChem CIDs returned: {len(all_cids):,}")



PROPERTY_FIELDS = [
    "Title",
    "CanonicalSMILES",
    "IsomericSMILES",
    "InChIKey",
    "MolecularFormula",
    "MolecularWeight",
]

def fetch_pubchem_properties(cids):
    if not cids:
        return []
    cid_text = ",".join(map(str, cids))
    fields = ",".join(PROPERTY_FIELDS)
    url = f"{PUBCHEM_BASE}/compound/cid/{cid_text}/property/{fields}/JSON"
    payload = cached_request_json("GET", url)
    return payload.get("PropertyTable", {}).get("Properties", [])

properties_by_cid = {}
for cid_batch in tqdm(list(chunked(all_cids, 100)), desc="PubChem properties"):
    try:
        for record in fetch_pubchem_properties(cid_batch):
            properties_by_cid[int(record["CID"])] = record
    except Exception as exc:
        failures.append({"stage": "properties", "cids": cid_batch, "error": repr(exc)})

morgan = rdFingerprintGenerator.GetMorganGenerator(radius=RDKIT_RADIUS, fpSize=RDKIT_FP_SIZE)

def connectivity_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if mol else None

query_rows = {str(row[id_col]): row for _, row in candidates.iterrows()}
query_fps = {
    query_id: morgan.GetFingerprint(row["_query_mol"])
    for query_id, row in query_rows.items()
}
query_connectivity = {
    query_id: Chem.MolToSmiles(row["_query_mol"], canonical=True, isomericSmiles=False)
    for query_id, row in query_rows.items()
}

hit_rows = []
for query_id, cids in tqdm(similarity_map.items(), desc="Local Tanimoto"):
    query_row = query_rows[query_id]
    query_fp = query_fps[query_id]
    current = []

    for cid in cids:
        prop = properties_by_cid.get(cid, {})
        hit_smiles = (
            prop.get("ConnectivitySMILES")
            or prop.get("CanonicalSMILES")
            or prop.get("SMILES")
            or prop.get("IsomericSMILES")
        )
        hit_mol = Chem.MolFromSmiles(str(hit_smiles)) if hit_smiles else None
        if hit_mol is None:
            failures.append({"stage": "parse_hit", "query_id": query_id, "cid": cid})
            continue

        hit_fp = morgan.GetFingerprint(hit_mol)
        tanimoto = float(DataStructs.TanimotoSimilarity(query_fp, hit_fp))
        if REQUIRE_RDKIT_THRESHOLD and tanimoto < RDKIT_TANIMOTO_THRESHOLD:
            continue

        row_out = {
            "query_id": query_id,
            "query_smiles": str(query_row[smiles_col]),
            "pubchem_cid": cid,
            "pubchem_title": prop.get("Title"),
            "hit_smiles": hit_smiles,
            "hit_isomeric_smiles": prop.get("IsomericSMILES"),
            "hit_inchikey": prop.get("InChIKey"),
            "molecular_formula": prop.get("MolecularFormula"),
            "molecular_weight": prop.get("MolecularWeight"),
            "pubchem_screen_threshold": PUBCHEM_THRESHOLD / 100.0,
            "rdkit_morgan_tanimoto": tanimoto,
            "same_connectivity_as_query": (
                connectivity_smiles(hit_smiles) == query_connectivity[query_id]
            ),
            "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        }

        # Carry selected QSAR and descriptor columns from the source file.
        for col in candidates.columns:
            low = col.lower()
            if col not in {smiles_col, "_query_mol"} and (
                low.startswith("p_")
                or "bace" in low
                or "ache" in low
                or low in {"dual_score", "qed", "mw", "logp", "tpsa", "hbd", "hba", "rotb"}
            ):
                row_out[f"query_{col}"] = query_row[col]
        current.append(row_out)

    current.sort(key=lambda x: x["rdkit_morgan_tanimoto"], reverse=True)
    if MAX_HITS_PER_QUERY_AFTER_RDKIT is not None:
        current = current[:MAX_HITS_PER_QUERY_AFTER_RDKIT]
    hit_rows.extend(current)

hits = pd.DataFrame(hit_rows)
if hits.empty:
    print("No hits passed the configured thresholds.")
else:
    hits = hits.sort_values(
        ["query_id", "rdkit_morgan_tanimoto", "pubchem_cid"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    print(f"Retained query–CID pairs: {len(hits):,}")
    print(hits.head())



def fetch_pubmed_xrefs(cids):
    if not cids:
        return {}
    cid_text = ",".join(map(str, cids))
    url = f"{PUBCHEM_BASE}/compound/cid/{cid_text}/xrefs/PubMedID/JSON"
    payload = cached_request_json("GET", url)
    result = {}
    for item in payload.get("InformationList", {}).get("Information", []):
        cid = int(item["CID"])
        result[cid] = [str(pmid) for pmid in item.get("PubMedID", [])]
    return result

kept_cids = sorted(hits["pubchem_cid"].unique()) if not hits.empty else []
xref_map = {}
for cid_batch in tqdm(list(chunked(kept_cids, 50)), desc="PubChem → PubMed"):
    try:
        batch_map = fetch_pubmed_xrefs(cid_batch)
        for cid in cid_batch:
            xref_map[int(cid)] = batch_map.get(int(cid), [])
    except Exception as exc:
        failures.append({"stage": "pubmed_xrefs", "cids": cid_batch, "error": repr(exc)})
        for cid in cid_batch:
            xref_map[int(cid)] = []

if not hits.empty:
    hits["n_linked_pubmed"] = hits["pubchem_cid"].map(lambda cid: len(xref_map.get(int(cid), [])))
print(f"Unique PMIDs linked to retained hits: {len({p for v in xref_map.values() for p in v}):,}")



EUTILS_SUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

def fetch_pubmed_summaries(pmids):
    if not pmids:
        return {}
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "json",
        "tool": "gflownet_similarity",
    }
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL
    payload = cached_request_json("GET", EUTILS_SUMMARY, params=params)
    result = payload.get("result", {})
    return {pmid: result.get(pmid, {}) for pmid in pmids}

all_pmids = sorted({pmid for values in xref_map.values() for pmid in values}, key=int)
pubmed_meta = {}
for pmid_batch in tqdm(list(chunked(all_pmids, 100)), desc="PubMed metadata"):
    try:
        pubmed_meta.update(fetch_pubmed_summaries(pmid_batch))
    except Exception as exc:
        failures.append({"stage": "pubmed_summary", "pmids": pmid_batch, "error": repr(exc)})

article_rows = []
if not hits.empty:
    for _, hit in hits.iterrows():
        cid = int(hit["pubchem_cid"])
        for pmid in xref_map.get(cid, []):
            meta = pubmed_meta.get(str(pmid), {})
            authors = "; ".join(
                author.get("name", "")
                for author in meta.get("authors", [])
                if author.get("name")
            )
            article_rows.append({
                "query_id": hit["query_id"],
                "pubchem_cid": cid,
                "rdkit_morgan_tanimoto": hit["rdkit_morgan_tanimoto"],
                "pmid": str(pmid),
                "article_title": meta.get("title"),
                "journal": meta.get("fulljournalname") or meta.get("source"),
                "publication_date": meta.get("pubdate"),
                "authors": authors,
                "doi_or_article_ids": "; ".join(
                    item.get("value", "")
                    for item in meta.get("articleids", [])
                    if item.get("value")
                ),
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })

articles = pd.DataFrame(article_rows)
if not articles.empty:
    articles = articles.drop_duplicates(
        ["query_id", "pubchem_cid", "pmid"]
    ).sort_values(
        ["query_id", "rdkit_morgan_tanimoto", "pmid"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

print(f"Query–CID–PMID rows: {len(articles):,}")
print(articles.head() if not articles.empty else articles)



# Per-query summary, including molecules with zero retained hits.
summary_rows = []
for _, row in candidates.iterrows():
    query_id = str(row[id_col])
    subset = hits[hits["query_id"] == query_id] if not hits.empty else pd.DataFrame()
    pmid_count = 0
    hit_with_literature = 0
    if not subset.empty:
        hit_with_literature = int((subset["n_linked_pubmed"] > 0).sum())
        pmid_count = len({
            pmid
            for cid in subset["pubchem_cid"].astype(int)
            for pmid in xref_map.get(cid, [])
        })
    summary_rows.append({
        "query_id": query_id,
        "query_smiles": str(row[smiles_col]),
        "n_pubchem_cids_screened": len(similarity_map.get(query_id, [])),
        "n_hits_retained": len(subset),
        "max_rdkit_morgan_tanimoto": (
            float(subset["rdkit_morgan_tanimoto"].max()) if not subset.empty else np.nan
        ),
        "n_exact_connectivity_hits": (
            int(subset["same_connectivity_as_query"].sum()) if not subset.empty else 0
        ),
        "n_hits_with_linked_pubmed": hit_with_literature,
        "n_unique_linked_pmids": pmid_count,
    })

summary = pd.DataFrame(summary_rows)

hits_csv = OUTPUT_DIR / "similarity_hits_pubchem.csv"
articles_csv = OUTPUT_DIR / "linked_pubmed_articles.csv"
summary_csv = OUTPUT_DIR / "summary_per_query.csv"
excel_path = OUTPUT_DIR / "pubchem_pubmed_similarity_203.xlsx"
failures_json = OUTPUT_DIR / "api_failures.json"
run_config_json = OUTPUT_DIR / "run_config.json"

hits.to_csv(hits_csv, index=False)
articles.to_csv(articles_csv, index=False)
summary.to_csv(summary_csv, index=False)
failures_json.write_text(json.dumps(failures, indent=2), encoding="utf-8")

run_config = {
    "input_csv": str(INPUT_CSV),
    "n_queries": int(len(candidates)),
    "pubchem_threshold": PUBCHEM_THRESHOLD / 100.0,
    "rdkit_tanimoto_threshold": RDKIT_TANIMOTO_THRESHOLD,
    "rdkit_radius": RDKIT_RADIUS,
    "rdkit_fp_size": RDKIT_FP_SIZE,
    "require_rdkit_threshold": REQUIRE_RDKIT_THRESHOLD,
    "max_pubchem_records_per_query": MAX_PUBCHEM_RECORDS_PER_QUERY,
    "max_hits_per_query_after_rdkit": MAX_HITS_PER_QUERY_AFTER_RDKIT,
    "test_mode": TEST_MODE,
}
run_config_json.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="query_summary", index=False)
    hits.to_excel(writer, sheet_name="pubchem_hits", index=False)
    articles.to_excel(writer, sheet_name="pubmed_articles", index=False)
    pd.DataFrame([run_config]).to_excel(writer, sheet_name="run_config", index=False)
    pd.DataFrame(failures).to_excel(writer, sheet_name="api_failures", index=False)

print("Saved:")
for path in [summary_csv, hits_csv, articles_csv, excel_path, failures_json, run_config_json]:
    print(" -", path)
print(summary.head())



import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

sns.histplot(summary["n_hits_retained"], bins=20, ax=axes[0], color="#3B82F6")
axes[0].set_title("Retained PubChem hits per query")
axes[0].set_xlabel("Number of hits")
axes[0].set_ylabel("Number of query molecules")

if not hits.empty:
    sns.histplot(hits["rdkit_morgan_tanimoto"], bins=20, ax=axes[1], color="#10B981")
axes[1].axvline(RDKIT_TANIMOTO_THRESHOLD, color="black", linestyle="--", linewidth=1)
axes[1].set_title("RDKit Morgan Tanimoto distribution")
axes[1].set_xlabel("Tanimoto similarity")
axes[1].set_ylabel("Query–hit pairs")

plt.tight_layout()
plot_path = OUTPUT_DIR / "similarity_search_overview.png"
plt.savefig(plot_path, dpi=200, bbox_inches="tight")
plt.show()

print("Queries with no retained PubChem hit:")
print(summary[summary["n_hits_retained"] == 0].head(20))

print("Highest-similarity non-identical analogs with linked PubMed records:")
if not hits.empty:
    review = hits[
        (~hits["same_connectivity_as_query"]) & (hits["n_linked_pubmed"] > 0)
    ].sort_values("rdkit_morgan_tanimoto", ascending=False)
    print(review.head(50))
