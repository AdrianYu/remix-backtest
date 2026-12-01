"""What well-known investors reported holding, from their quarterly 13F filings to the SEC.

A 13F lists a manager's long positions in US-listed securities at a quarter's end and is filed up to 45 days later. The
SEC publishes every filing free at data.sec.gov and www.sec.gov/Archives, with the moment it was accepted, which is the
moment it became public. That moment is what a copy may act on: a backtest that used the quarter's end would trade on
holdings nobody could see yet.

    Sec13F(cache_dir).history(cik, start, end)  -> one entry per filing visible in the window (and the one in force at
                                                   its start): when it became public, the quarter it reports, and the
                                                   weight of each ticker in it

Holdings are reported by CUSIP; OpenFIGI's free mapping service turns those into tickers (25 requests a minute without
a key, ten codes a request). Options (a `putCall` line) and bonds (principal amounts) are left out: a copy holds the
shares. A position whose code has no US ticker is left out too, and the share of the filing's value that went
unmapped is reported. Everything is cached under `cache_dir`: a filing never changes once made, so only the list of an
investor's filings is fetched again, at most twice a day.

Requests to the SEC declare who is asking, as its fair-access policy asks ("Sample Company Name
AdminContact@<sample company domain>.com"): the caller's name (`app`, by default this package's) and the contact in
the SEC_CONTACT environment variable. Without the variable they carry the name alone. Set it to your own contact before
fetching filings. OpenFIGI is sent no contact.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

log = logging.getLogger(__name__)

SEC_DATA = "https://data.sec.gov"
SEC_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
FIGI = "https://api.openfigi.com/v3/mapping"
APP_NAME = "remix-backtest"  # who the requests say is asking, unless the caller names itself
LIST_TTL_S = 12 * 3600  # how long a fetched list of filings is trusted before it is asked for again
FIGI_BATCH = 10
FIGI_PAUSE_S = 2.6  # 25 requests a minute without a key
NEW_YORK = "America/New_York"
CLOSE_HOUR = 16  # a filing accepted after the close is public for the next session's decisions

# Well-known investors by CIK -> the name people know. Any CIK works in the operator; these are the ones its
# description lists.
EXPERTS: dict[str, str] = {
    "0001067983": "Berkshire Hathaway",
    "0001647251": "TCI Fund Management",
    "0001167483": "Tiger Global Management",
    "0001040273": "Third Point",
    "0001656456": "Appaloosa",
}

US_EXCH = {"US", "UN", "UW", "UQ", "UA", "UP", "UR", "UF", "UV", "UC", "UB", "UM", "UX", "UD", "UT", "VY", "VJ", "VK"}  # OpenFIGI's US listing codes
MIRROR_EXCH = {"MM", "MF", "MU"}  # Mexico lists US shares under their US ticker with a '*': how a taken-over company's ticker is still found
_STOP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "NEW", "DEL", "THE", "HOLDINGS", "HLDGS", "HOLDING", "GROUP", "GRP",
         "CL", "CLASS", "SA", "NV", "AG", "SE", "LP", "LLC", "COM", "SHS", "ORD", "ADR", "SPONSORED", "TR", "TRUST", "FD", "FUND", "AMP"}


def name_tokens(name: str) -> list[str]:
    words = re.sub(r"[^A-Z0-9 ]", " ", re.sub(r"&AMP;|&", " ", str(name).upper()).replace("'", "")).split()
    return [w for w in words if w not in _STOP and not (len(w) == 1 and w in "ABC")]


def same_company(a: str, b: str) -> bool:
    """Whether two names are the same company: the same first significant word, or a shared significant word of four
    letters or more. Loose on purpose (names are abbreviated differently everywhere), strict enough to tell Discover
    Financial from DFS Furniture."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return False
    if ta[0] == tb[0] or {w for w in ta if len(w) >= 4} & {w for w in tb if len(w) >= 4}:
        return True
    ja, jb = "".join(ta), "".join(tb)  # initials written apart or together: "P G & E" and "PG&E"
    return len(ja) >= 3 and len(jb) >= 3 and (ja.startswith(jb[:3]) and jb.startswith(ja[:3])) and (ja in jb or jb in ja)


_SECURITY_TYPES = {"Common Stock", "ADR", "REIT", "ETP", "Closed-End Fund", "Mutual Fund", "Depositary Receipt", "MLP", "Ltd Part",
                   "Unit", "Tracking Stk", "NY Reg Shrs", "GDR", "Royalty Trst", "Stapled Security", "Preference"}


def norm_cik(cik: str | int) -> str:
    digits = re.sub(r"\D", "", str(cik))
    if not digits:
        raise ValueError(f"not a CIK: {cik!r}")
    return f"{int(digits):010d}"


def visible_day(accepted: str) -> pd.Timestamp:
    """The first New York calendar day on whose close a filing accepted at `accepted` (UTC, ISO) could be acted on:
    the same day when it was accepted before the 16:00 close, the next day otherwise."""
    t = pd.Timestamp(accepted)
    t = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(NEW_YORK)
    day = t.normalize().tz_localize(None)
    return day if t.hour < CLOSE_HOUR else day + pd.Timedelta(days=1)


def parse_info_table(xml: str) -> list[dict[str, Any]]:
    """The holdings lines of a 13F information table, namespaces ignored. One dict a line; a security can have several
    lines (one per sub-manager), summed later."""
    rows = []
    for block in re.findall(r"<(?:\w+:)?infoTable>(.*?)</(?:\w+:)?infoTable>", xml, flags=re.S):
        def tag(name: str) -> str | None:
            m = re.search(rf"<(?:\w+:)?{name}>\s*([^<]*?)\s*</(?:\w+:)?{name}>", block, flags=re.S)
            return m.group(1) if m else None
        try:
            value = float((tag("value") or "0").replace(",", ""))
            shares = float((tag("sshPrnamt") or "0").replace(",", ""))
        except ValueError:
            continue
        rows.append({"cusip": (tag("cusip") or "").upper(), "name": tag("nameOfIssuer") or "", "class": tag("titleOfClass") or "",
                     "value": value, "shares": shares, "kind": (tag("sshPrnamtType") or "SH").upper(), "put_call": (tag("putCall") or "").upper() or None})
    return rows


def amendment_type(primary_xml: str) -> str | None:
    m = re.search(r"<(?:\w+:)?amendmentType>\s*([^<]+?)\s*<", primary_xml)
    return m.group(1).strip().upper() if m else None


class Sec13F:
    def __init__(self, cache_dir: Path, transport: httpx.BaseTransport | None = None, figi_transport: httpx.BaseTransport | None = None,
                 pause: float = 0.12, contact: str | None = None, app: str = APP_NAME) -> None:
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        who = (contact if contact is not None else os.environ.get("SEC_CONTACT", "")).strip()
        agent = f"{app} {who}" if who else f"{app} research client"
        self._http = httpx.Client(headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}, timeout=60, transport=transport, follow_redirects=True)
        self._figi = httpx.Client(headers={"Content-Type": "application/json"}, timeout=60, transport=figi_transport)
        self._pause = pause  # the SEC asks for at most ten requests a second
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- files
    def _read(self, name: str, default: Any) -> Any:
        f = self.dir / name
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            return default

    def _write(self, name: str, data: Any) -> None:
        f = self.dir / name
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f.suffix + ".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(f)

    def _get(self, url: str, tries: int = 4) -> httpx.Response:
        """A GET with the SEC's pace, retried with a growing pause on a server error or a dropped connection."""
        for attempt in range(tries):
            time.sleep(self._pause if attempt == 0 else 2.0 * attempt)
            try:
                r = self._http.get(url)
            except httpx.TransportError:
                if attempt == tries - 1:
                    raise
                continue
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
        r.raise_for_status()
        return r

    # ---------------------------------------------------------------- the list of filings
    def filings(self, cik: str | int) -> list[dict[str, Any]]:
        """Every 13F-HR and 13F-HR/A the manager filed, oldest first: accession, form, report_date (the quarter's end),
        accepted (UTC, ISO). Cached; asked for again after LIST_TTL_S."""
        c = norm_cik(cik)
        cached = self._read(f"{c}/filings.json", None)
        if cached and time.time() - cached.get("fetched", 0) < LIST_TTL_S:
            return cached["filings"]
        try:
            doc = self._get(f"{SEC_DATA}/submissions/CIK{c}.json").json()
            blocks = [doc["filings"]["recent"]]
            for extra in doc["filings"].get("files", []):
                blocks.append(self._get(f"{SEC_DATA}/submissions/{extra['name']}").json())
        except (httpx.HTTPError, ValueError, KeyError) as e:
            if cached:  # the SEC is out of reach: the last list stands, it can only be missing the newest filing
                log.warning("13F list for %s not refreshed: %s", c, e)
                return cached["filings"]
            raise
        out: dict[str, dict[str, Any]] = {}
        for b in blocks:
            for i, form in enumerate(b.get("form", [])):
                if form not in ("13F-HR", "13F-HR/A"):
                    continue
                acc = b["accessionNumber"][i]
                out[acc] = {"accession": acc, "form": form, "report_date": b["reportDate"][i], "accepted": b["acceptanceDateTime"][i]}
        rows = sorted(out.values(), key=lambda r: r["accepted"])
        self._write(f"{c}/filings.json", {"fetched": time.time(), "name": doc.get("name"), "filings": rows})
        return rows

    def name(self, cik: str | int) -> str | None:
        return (self._read(f"{norm_cik(cik)}/filings.json", {}) or {}).get("name")

    # ---------------------------------------------------------------- one filing
    def holdings(self, cik: str | int, accession: str) -> dict[str, Any]:
        """One filing's lines and, for an amendment, whether it restates the quarter or adds to it. Cached for good."""
        c = norm_cik(cik)
        key = f"{c}/{accession}.json"
        hit = self._read(key, None)
        if hit is not None:
            return hit
        folder = f"{SEC_ARCHIVE}/{int(c)}/{accession.replace('-', '')}"
        items = [i["name"] for i in self._get(f"{folder}/index.json").json()["directory"]["item"]]
        xmls = [n for n in items if n.lower().endswith(".xml")]
        primary = next((n for n in xmls if "primary" in n.lower()), None)
        table = next((n for n in xmls if n != primary), None)
        lines = parse_info_table(self._get(f"{folder}/{table}").text) if table else []
        amend = amendment_type(self._get(f"{folder}/{primary}").text) if primary else None
        doc = {"accession": accession, "amendment": amend, "lines": lines}
        self._write(key, doc)
        return doc

    # ---------------------------------------------------------------- codes to tickers
    def tickers(self, cusips: list[str]) -> dict[str, str | None]:
        """CUSIP -> US ticker (share classes as BRK.B), or None when there is none. Cached for good, misses included."""
        found = self.securities(cusips)
        return {c: (found[c] or {}).get("ticker") for c in cusips}

    def securities(self, cusips: list[str]) -> dict[str, dict[str, str] | None]:
        """CUSIP -> {"ticker", "name" (the security's current name), "via": "us" or "mirror"}, or None when it has no
        US ticker. Cached for good, misses included; a lookup that failed is not cached."""
        with self._lock:
            known: dict[str, Any] = {c: v for c, v in self._read("cusip_tickers.json", {}).items() if v is None or isinstance(v, dict)}
            todo = [c for c in dict.fromkeys(cusips) if c and c not in known]
            for i in range(0, len(todo), FIGI_BATCH):
                batch = todo[i:i + FIGI_BATCH]
                for id_type in ("ID_CUSIP", "ID_CINS"):
                    ask = [c for c in batch if known.get(c) is None]
                    if not ask:
                        break
                    try:
                        time.sleep(FIGI_PAUSE_S if i or id_type != "ID_CUSIP" else 0)
                        r = self._figi.post(FIGI, json=[{"idType": id_type, "idValue": c} for c in ask])
                        if r.status_code == 429:
                            time.sleep(60)
                            r = self._figi.post(FIGI, json=[{"idType": id_type, "idValue": c} for c in ask])
                        r.raise_for_status()
                        answers = r.json()
                    except (httpx.HTTPError, ValueError) as e:
                        log.warning("ticker lookup for %d codes failed: %s", len(ask), e)
                        answers = None
                    if answers is None:
                        break  # not cached at all: asked again next time
                    for c, a in zip(ask, answers):
                        data = [d for d in (a.get("data") or []) if d.get("ticker")]
                        us = sorted((d for d in data if d.get("exchCode") in US_EXCH), key=lambda d: (d.get("exchCode") != "US", d.get("securityType") not in _SECURITY_TYPES))
                        mirror = [d for d in data if d.get("exchCode") in MIRROR_EXCH and str(d.get("ticker", "")).endswith("*")]
                        pick, via = (us[0], "us") if us else ((mirror[0], "mirror") if mirror else (None, None))
                        known[c] = ({"ticker": pick["ticker"].rstrip("*").replace("/", ".").replace(" ", "."), "name": pick.get("name") or "", "via": via}
                                    if pick else None)  # None: answered, and there is no US ticker
                self._write("cusip_tickers.json", known)
            return {c: known.get(c) for c in cusips}

    # ---------------------------------------------------------------- what a copy holds
    def history(self, cik: str | int, start: str, end: str, confirm: Any = None) -> list[dict[str, Any]]:
        """The manager's reported portfolio as it stood after each filing that became public in [start, end], plus the
        one in force at `start`, oldest first: {"visible": first New York day it can be acted on, "report_date",
        "accession", "weights": {ticker: share of the copied value}, "unmapped": share of the filing's value with no US
        ticker, "skipped_options": number of option lines left out}. An amendment that restates a quarter replaces it;
        one that adds new holdings adds to it; both count from their own acceptance.

        `confirm(ticker, current_name) -> bool`, when given, must accept a ticker before it is held: the price source
        has to resolve it to the same company on a US market. An old ticker can belong to another
        company today, and pricing a holding with the wrong company's prices is a wrong number. A ticker it refuses
        counts as unmapped."""
        start_t, end_t = pd.Timestamp(start), pd.Timestamp(end)
        rows = self.filings(cik)
        quarters: dict[str, dict[str, Any]] = {}  # report_date -> {cusip: line totals}
        states: list[dict[str, Any]] = []
        for f in rows:
            vis = visible_day(f["accepted"])
            if vis > end_t:
                break
            doc = self.holdings(cik, f["accession"])
            lines = doc["lines"]
            q = f["report_date"]
            if f["form"] == "13F-HR" or doc.get("amendment") == "RESTATEMENT" or q not in quarters:
                quarters[q] = {"lines": list(lines)}
            else:  # NEW HOLDINGS, or an amendment that says nothing: added to the quarter's report
                quarters[q] = {"lines": quarters[q]["lines"] + list(lines)}
            latest_q = max(quarters)
            if q != latest_q:
                continue  # an amendment to an older quarter does not change what the newest report says
            states.append({"visible": vis, "report_date": q, "accession": f["accession"], "lines": quarters[q]["lines"]})
        before = [s for s in states if s["visible"] <= start_t]
        keep = ([before[-1]] if before else []) + [s for s in states if s["visible"] > start_t]
        all_cusips = sorted({ln["cusip"] for s in keep for ln in s["lines"]})
        sec = self.securities(all_cusips) if all_cusips else {}
        tick: dict[str, str | None] = {}
        for c, v in sec.items():
            ok = v is not None and (confirm is None or confirm(v["ticker"], v["name"]))
            tick[c] = v["ticker"] if ok else None
        out = []
        for s in keep:
            value: dict[str, float] = {}
            total = unmapped = 0.0
            options = 0
            for ln in s["lines"]:
                if ln.get("put_call"):
                    options += 1
                    continue
                if ln.get("kind") != "SH" or ln["value"] <= 0:
                    continue
                total += ln["value"]
                t = tick.get(ln["cusip"])
                if t is None:
                    unmapped += ln["value"]
                    continue
                value[t] = value.get(t, 0.0) + ln["value"]
            held = sum(value.values())
            weights = {t: v / held for t, v in sorted(value.items(), key=lambda kv: -kv[1])} if held > 0 else {}
            out.append({"visible": str(s["visible"].date()), "report_date": s["report_date"], "accession": s["accession"], "weights": weights,
                        "unmapped": round(unmapped / total, 6) if total > 0 else 0.0, "skipped_options": options})
        return out
