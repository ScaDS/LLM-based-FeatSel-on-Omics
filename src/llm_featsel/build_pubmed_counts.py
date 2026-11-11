"""
Build data/reference/pubmed_counts.csv: PubMed publication counts per cancer type
(research-volume axis of Figure 5).

One NCBI E-utilities esearch per cancer type; the synonyms in CANCER_MAP are
OR-combined as "term"[Title/Abstract]. Counts change as PubMed grows, so the
archived CSV (queried 2026-05-05) is what the figures use; rerun only to update.

Usage:
    python -m llm_featsel.build_pubmed_counts [--config ...] [--out path.csv]
"""

import argparse
import csv
import time

import requests

from llm_featsel.config import display_path, load_config

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
REQUEST_DELAY = 0.4   # free tier: max 3 requests/s

# display name (TCGA label) -> synonyms, OR-combined in the query
CANCER_MAP = {
    "Adrenocortical Carcinoma": [
        "adrenocortical carcinoma",
        "adrenal cortical carcinoma",
        "ACC",
    ],
    "Bladder Cancer": [
        "bladder cancer",
        "urothelial carcinoma",
        "bladder urothelial carcinoma",
        "transitional cell carcinoma bladder",
    ],
    "Breast Cancer": [
        "breast cancer",
        "breast carcinoma",
        "breast neoplasm",
        "mammary carcinoma",
    ],
    "Cervical Cancer": [
        "cervical cancer",
        "cervical carcinoma",
        "cervix cancer",
        "cervical squamous cell carcinoma",
        "cervical adenocarcinoma",
    ],
    "Cholangiocarcinoma": [
        "cholangiocarcinoma",
        "bile duct cancer",
        "biliary tract cancer",
        "intrahepatic cholangiocarcinoma",
    ],
    "Colorectal Cancer": [
        "colorectal cancer",
        "colon cancer",
        "rectal cancer",
        "colorectal carcinoma",
        "CRC",
    ],
    "Endometrial Cancer": [
        "endometrial cancer",
        "endometrial carcinoma",
        "uterine cancer",
        "endometrioid carcinoma",
    ],
    # TCGA aggregate: esophageal + gastric adenocarcinomas
    "Esophagogastric Adenocarcinoma": [
        "esophageal adenocarcinoma",
        "gastric adenocarcinoma",
        "gastroesophageal adenocarcinoma",
        "stomach adenocarcinoma",
    ],
    # TCGA aggregate: all esophageal + gastric cancer histologies
    "Esophagogastric Cancer": [
        "esophageal cancer",
        "gastric cancer",
        "stomach cancer",
        "esophageal carcinoma",
        "gastroesophageal cancer",
    ],
    "Glioblastoma": [
        "glioblastoma",
        "glioblastoma multiforme",
        "GBM",
    ],
    "Glioma": [
        "glioma",
        "astrocytoma",
        "oligodendroglioma",
        "diffuse glioma",
    ],
    "Head and Neck Cancer": [
        "head and neck cancer",
        "head and neck squamous cell carcinoma",
        "HNSCC",
        "oral cancer",
        "oropharyngeal cancer",
        "laryngeal cancer",
    ],
    # TCGA aggregate: HCC + cholangiocarcinoma + gallbladder
    "Hepatobiliary Cancer": [
        "hepatocellular carcinoma",
        "liver cancer",
        "HCC",
        "hepatobiliary cancer",
        "gallbladder cancer",
        "biliary cancer",
    ],
    "Leukemia": [
        "leukemia",
        "acute myeloid leukemia",
        "AML",
        "chronic lymphocytic leukemia",
        "CLL",
        "acute lymphoblastic leukemia",
        "ALL",
    ],
    "Mature B-Cell Neoplasms": [
        "B-cell lymphoma",
        "diffuse large B-cell lymphoma",
        "DLBCL",
        "follicular lymphoma",
        "mantle cell lymphoma",
        "B-cell neoplasm",
    ],
    "Melanoma": [
        "melanoma",
        "cutaneous melanoma",
        "malignant melanoma",
    ],
    # TCGA catch-all; main subtypes assigned to this bucket
    "Miscellaneous Neuroepithelial Tumor": [
        "ependymoma",
        "medulloblastoma",
        "craniopharyngioma",
        "pineal tumor",
        "choroid plexus carcinoma",
        "neuroepithelial tumor",
    ],
    "Non-Seminomatous Germ Cell Tumor": [
        "non-seminomatous germ cell tumor",
        "germ cell tumor",
        "testicular cancer",
        "testicular germ cell tumor",
        "NSGCT",
    ],
    "Non-Small Cell Lung Cancer": [
        "non-small cell lung cancer",
        "NSCLC",
        "lung adenocarcinoma",
        "lung squamous cell carcinoma",
    ],
    "Ocular Melanoma": [
        "uveal melanoma",
        "ocular melanoma",
        "choroidal melanoma",
        "intraocular melanoma",
    ],
    "Ovarian Epithelial Tumor": [
        "ovarian cancer",
        "ovarian carcinoma",
        "ovarian epithelial tumor",
        "high-grade serous ovarian cancer",
        "epithelial ovarian cancer",
    ],
    "Pancreatic Cancer": [
        "pancreatic cancer",
        "pancreatic ductal adenocarcinoma",
        "PDAC",
        "pancreatic carcinoma",
    ],
    "Pheochromocytoma": [
        "pheochromocytoma",
        "paraganglioma",
        "PPGL",
        "chromaffin tumor",
    ],
    "Pleural Mesothelioma": [
        "pleural mesothelioma",
        "malignant mesothelioma",
        "mesothelioma",
    ],
    "Prostate Cancer": [
        "prostate cancer",
        "prostate carcinoma",
        "prostate adenocarcinoma",
        "PCa",
    ],
    "Renal Clear Cell Carcinoma": [
        "clear cell renal cell carcinoma",
        "ccRCC",
        "renal clear cell carcinoma",
        "clear cell kidney cancer",
    ],
    "Renal Non-Clear Cell Carcinoma": [
        "papillary renal cell carcinoma",
        "chromophobe renal cell carcinoma",
        "non-clear cell renal cell carcinoma",
        "renal cell carcinoma",
    ],
    "Sarcoma": [
        "sarcoma",
        "soft tissue sarcoma",
        "osteosarcoma",
        "leiomyosarcoma",
        "liposarcoma",
    ],
    "Seminoma": [
        "seminoma",
        "testicular seminoma",
        "pure seminoma",
    ],
    "Thymic Epithelial Tumor": [
        "thymoma",
        "thymic carcinoma",
        "thymic epithelial tumor",
        "thymic neoplasm",
    ],
    "Thyroid Cancer": [
        "thyroid cancer",
        "papillary thyroid carcinoma",
        "thyroid carcinoma",
        "follicular thyroid carcinoma",
        "PTC",
    ],
    # TCGA label covers undifferentiated/poorly differentiated gastric adenocarcinoma
    "Undifferentiated Stomach Adenocarcinoma": [
        "gastric adenocarcinoma",
        "stomach adenocarcinoma",
        "undifferentiated gastric cancer",
        "poorly differentiated gastric carcinoma",
    ],
}


def build_term(synonyms: list) -> str:
    return " OR ".join(f'"{s}"[Title/Abstract]' for s in synonyms)


def pubmed_count(synonyms: list, retries: int = 3) -> int:
    params = {"db": "pubmed", "term": build_term(synonyms), "rettype": "count", "retmode": "json"}
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(ESEARCH_URL, params=params, timeout=15)
            r.raise_for_status()
            return int(r.json()["esearchresult"]["count"])
        except (requests.RequestException, KeyError, ValueError) as e:
            print(f"  attempt {attempt}/{retries} failed: {e}")
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"PubMed query failed: {build_term(synonyms)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Query PubMed counts per cancer type.")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None, help="Output CSV (default: paths.pubmed_counts)")
    a = p.parse_args()
    out = a.out or load_config(a.config)["paths"]["pubmed_counts"]

    rows = []
    for name, synonyms in CANCER_MAP.items():
        rows.append(dict(cancer_type=name, pubmed_search_terms=" | ".join(synonyms),
                         pubmed_count=pubmed_count(synonyms)))
        print(f"  {name:<45} {rows[-1]['pubmed_count']:>10,}")
        time.sleep(REQUEST_DELAY)
    rows.sort(key=lambda r: r["pubmed_count"], reverse=True)
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "cancer_type", "pubmed_search_terms", "pubmed_count"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {display_path(out)}")


if __name__ == "__main__":
    main()
