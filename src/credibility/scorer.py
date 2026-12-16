"""Source credibility [E]: score the publisher of each piece of evidence.

Lookup order (first match wins):
1. Iffy News index of unreliable sites -> its own score (0.0-0.4), reason includes the
   Media Bias/Fact Check (MBFC) factual rating.
2. Curated allowlist (trusted_domains.csv): news agencies, major outlets, fact-checkers.
   Needed because Iffy only lists *unreliable* sites; absence from Iffy is not proof of quality.
3. Government / academic domain suffixes (.gov, .gov.my, .edu, .edu.my ...).
4. Anything else -> neutral UNKNOWN_DOMAIN_SCORE (0.5).
"""
import csv
from dataclasses import dataclass
from pathlib import Path

from src.config import IFFY_CSV, TRUSTED_DOMAINS_CSV, UNKNOWN_DOMAIN_SCORE
from src.credibility.domains import host_and_path, hostname, registered_domain

MBFC_FACT = {"VL": "very low", "L": "low", "M": "mixed", "MF": "mostly factual", "H": "high"}
MBFC_BIAS = {"FN": "questionable source", "CP": "conspiracy-pseudoscience", "LC": "left-center"}

GOV_SUFFIXES = (".gov", ".gov.my", ".gov.uk", ".gov.sg", ".gov.au", ".gov.id", ".mil", ".int")
EDU_SUFFIXES = (".edu", ".edu.my", ".ac.uk", ".edu.au", ".edu.sg", ".ac.id")


@dataclass
class CredibilityResult:
    domain: str
    score: float          # C in the fusion formula, 0-1
    category: str         # low_credibility | trusted | fact_checker | government | academic | unknown
    reason: str


class CredibilityScorer:
    def __init__(self, iffy_csv: Path = IFFY_CSV, trusted_csv: Path = TRUSTED_DOMAINS_CSV,
                 unknown_score: float = UNKNOWN_DOMAIN_SCORE):
        self.unknown_score = unknown_score
        self.iffy, self.iffy_paths = {}, {}
        with open(iffy_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row["Domain"].strip().lower().removeprefix("www.").rstrip("/")
                (self.iffy_paths if "/" in key else self.iffy)[key] = row
        self.trusted = {}
        with open(trusted_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.trusted[row["domain"].strip().lower()] = row

    def _iffy_match(self, url_or_domain, host, reg):
        hp = host_and_path(url_or_domain)
        for key, row in self.iffy_paths.items():           # path-level entries, e.g. medium.com/<blog>
            if hp == key or hp.startswith(key + "/"):
                return key, row
        for key in (host, reg):
            if key in self.iffy:
                return key, self.iffy[key]
        return None, None

    def score(self, url_or_domain: str) -> CredibilityResult:
        host = hostname(url_or_domain)
        reg = registered_domain(url_or_domain)
        if not reg:
            return CredibilityResult("", self.unknown_score, "unknown", "No source domain available")

        key, row = self._iffy_match(url_or_domain, host, reg)
        if row is not None:
            fact = MBFC_FACT.get(row["MBFC Fact"], row["MBFC Fact"])
            bias = MBFC_BIAS.get(row["MBFC Bias"], row["MBFC Bias"])
            return CredibilityResult(key, float(row["Score"]), "low_credibility",
                                     f"Listed in Iffy News index of unreliable sites "
                                     f"(MBFC factual reporting: {fact}; {bias})")

        for key in (host, reg):
            if key in self.trusted:
                t = self.trusted[key]
                return CredibilityResult(key, float(t["score"]), t["category"], t["reason"])

        if reg.endswith(GOV_SUFFIXES) or host.endswith(GOV_SUFFIXES):
            return CredibilityResult(reg, 0.9, "government", "Official government website")
        if reg.endswith(EDU_SUFFIXES) or host.endswith(EDU_SUFFIXES):
            return CredibilityResult(reg, 0.8, "academic", "Academic institution website")
        return CredibilityResult(reg, self.unknown_score, "unknown",
                                 "Not in Iffy News or the trusted list: neutral score")
