"""
Download a public 10-K filing from SEC EDGAR and save it as plain text in
data/raw/ so the ingestion script can index it.

The repo ships no financial documents, so this is how the evaluation corpus is
produced: a real filing, downloaded from the SEC, not a fixture.

Usage:
    python scripts/fetch_corpus.py --cik 0000320193 --out data/raw/aapl_10k_fy2026.txt
"""

import argparse
import html
import json
import os
import re
import urllib.request

USER_AGENT = os.getenv(
    "SEC_USER_AGENT", "FinRAG evaluation script contact@example.com"
)


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def latest_10k(cik: str) -> dict:
    cik = cik.lstrip("0")
    data = json.loads(_get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    recent = data["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][i].replace("-", "")
            return {
                "accession": recent["accessionNumber"][i],
                "filed": recent["filingDate"][i],
                "url": (
                    f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                    f"{accession}/{recent['primaryDocument'][i]}"
                ),
            }
    raise SystemExit("No 10-K found in the recent filings.")


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)</(p|div|tr|table|h[1-6]|li)>", "\n", raw)
    raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    # The XBRL context block at the top of the document is not prose; the
    # filing itself starts at the cover page.
    start = text.find("UNITED STATES")
    return text[start:] if start > 0 else text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cik", default="0000320193", help="SEC CIK of the company")
    parser.add_argument("--out", default="data/raw/aapl_10k_fy2026.txt")
    args = parser.parse_args()

    filing = latest_10k(args.cik)
    print(f"[corpus] latest 10-K filed {filing['filed']}: {filing['url']}")
    text = html_to_text(_get(filing["url"]).decode("utf-8", errors="ignore"))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"[corpus] wrote {len(text):,} characters to {args.out}")


if __name__ == "__main__":
    main()
