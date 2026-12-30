"""Download the extra years and every prescriber of each new drug. Usage: python stage2_fetch.py DATA_DIR"""
import sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .config import SPECIALTIES
from fetch import get, rows, save, TITLE
from .stage2_config import ALL
def starts(base, name):
    f = urllib.parse.urlencode({"filter[a][condition][path]": "Gnrc_Name", "filter[a][condition][operator]": "STARTS_WITH", "filter[a][condition][value]": name.title()}); out = []
    while True:
        part = get(f"{base}?{f}&size=5000&offset={len(out)}"); out += part
        if len(part) < 5000: break
    n = int(get(f"{base}/stats?{f}")["found_rows"])
    if len(out) != n or any(not r["Gnrc_Name"].lower().startswith(name) for r in out): raise SystemExit(f"Problem with {name}: {len(out)} {n}")
    return out
def main(out):
    out = Path(out); urls = {}
    for d in get("https://data.cms.gov/data.json")["dataset"]:
        if d["title"].startswith(TITLE + " : "):
            for x in d["distribution"]:
                if x.get("format") == "API": urls.setdefault(int(x["temporal"][0]["startDate"][:4]), x["accessURL"].rstrip("/"))
    def year(y):
        if (out / f"partd_oncology_{y}.csv").exists(): return
        data = [r for s in SPECIALTIES for r in rows(urls[y], "Prscrbr_Type", s)]; save(out / f"partd_oncology_{y}.csv", data); print(y, len(data), flush=True)
    def drug(a):
        g, y = a; p = out / f"adopters_{g}_{y}.csv"
        if not p.exists(): save(p, starts(urls[y], g))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(year, range(2013, 2023))); list(ex.map(drug, [(g, v[0] + k) for g, v in ALL.items() for k in (0, 1)]))
    print("done")
if __name__ == "__main__": main(sys.argv[1])
