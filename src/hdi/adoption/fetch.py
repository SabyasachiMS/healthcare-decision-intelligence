"""Download from data.cms.gov: all oncology rows per year, and every prescriber of each launch drug in its two outcome years.
Usage: python fetch.py DATA_DIR"""
import csv, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .config import SPECIALTIES, YEARS, LAUNCHES
TITLE = "Medicare Part D Prescribers - by Provider and Drug"
KEEP = ["Prscrbr_NPI", "Prscrbr_Type", "Brnd_Name", "Gnrc_Name", "Tot_Clms", "Tot_Drug_Cst"]
def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r: return json.load(r)
        except Exception:
            if t == tries - 1: raise
            time.sleep(4 * (t + 1))
def rows(base, field, value):
    """All rows where field equals value, checked against the count CMS reports and for repeats."""
    f = urllib.parse.urlencode({f"filter[{field}]": value}); out = []
    while True:
        part = get(f"{base}?{f}&size=5000&offset={len(out)}"); out += part
        if len(part) < 5000: break
    n = int(get(f"{base}/stats?{f}")["found_rows"])
    keys = {(r["Prscrbr_NPI"], r["Brnd_Name"], r["Gnrc_Name"]) for r in out}
    if any(r[field] != value for r in out) or len(out) != n or len(keys) != n: raise SystemExit(f"Incomplete or repeated rows: {value} {len(out)} {len(keys)} {n}")
    return out
def save(path, data):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, KEEP, extrasaction="ignore"); w.writeheader(); w.writerows(data)
def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); urls = {}
    for d in get("https://data.cms.gov/data.json")["dataset"]:
        if d["title"].startswith(TITLE + " : "):
            for x in d["distribution"]:
                if x.get("format") == "API": urls.setdefault(int(x["temporal"][0]["startDate"][:4]), x["accessURL"].rstrip("/"))
    def year(y):
        data = [r for s in SPECIALTIES for r in rows(urls[y], "Prscrbr_Type", s)]; save(out / f"partd_oncology_{y}.csv", data)
        print(y, len(data), "oncology rows,", len({r["Prscrbr_NPI"] for r in data}), "physicians", flush=True)
    def adopters(a):
        g, y = a; data = rows(urls[y], "Gnrc_Name", g.title()); save(out / f"adopters_{g}_{y}.csv", data); print(g, y, "done", flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(year, YEARS)); list(ex.map(adopters, [(g, v[0] + k) for g, v in LAUNCHES.items() for k in (0, 1)]))
if __name__ == "__main__": main(sys.argv[1])
