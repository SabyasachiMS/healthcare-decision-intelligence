"""Build influence_YYYY.csv from the official Open Payments archives, read inside the zip files.
Usage: python influence.py PAYMENTS_DIR DATA_DIR
PAYMENTS_DIR holds the program year zips (2014, 2016, 2017, 2018) and the covered recipient profile supplement CSV."""
import sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from .config import LAUNCHES
ROLES = r"consulting fee|honoraria|services other than consulting|serving as faculty"
def member(src, kind, y):
    for z in sorted(Path(src).iterdir()):
        if z.suffix.lower() == ".zip":
            for n in zipfile.ZipFile(z).namelist():
                if f"_{kind}_PGYR{y}" in n: return z, n
        elif f"_{kind}_PGYR{y}" in z.name: return z, None
    raise SystemExit(f"No {kind} file for {y}")
def chunks(src, kind, y, want, size):
    z, n = member(src, kind, y); op = (lambda: open(z, "rb")) if n is None else (lambda: zipfile.ZipFile(z).open(n))
    cols = list(pd.read_csv(op(), nrows=0).columns)
    use = want(cols); return use, pd.read_csv(op(), usecols=use, dtype=str, chunksize=size, encoding="utf-8", encoding_errors="replace")
def pick(cols, *names): return [c for c in names if c in cols]
def year(a):
    src, out, y = a
    s = next(Path(src).glob("*PRFL_SPLMTL*.csv"))
    t = pd.read_csv(s, dtype=str, encoding_errors="replace", usecols=["Covered_Recipient_Profile_ID", "Covered_Recipient_NPI", "Associated_Covered_Recipient_Profile_ID_1", "Associated_Covered_Recipient_Profile_ID_2"]).dropna(subset=["Covered_Recipient_NPI"])
    link = {}
    for c in ("Covered_Recipient_Profile_ID", "Associated_Covered_Recipient_Profile_ID_1", "Associated_Covered_Recipient_Profile_ID_2"):   # a main ID wins over an associated one
        for i, n in zip(t[c], t["Covered_Recipient_NPI"]):
            if isinstance(i, str): link.setdefault(i, n)
    def npi(ids, own):   # the NPI in the payment row where given, else the profile file
        m = ids.map(link); return own.fillna(m) if own is not None else m
    NAT, CO = "Nature_of_Payment_or_Transfer_of_Value", "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_ID"
    use, it = chunks(src, "GNRL", y, lambda c: pick(c, "Covered_Recipient_Profile_ID", "Physician_Profile_ID", "Covered_Recipient_NPI", NAT, CO), 500000)
    pid = [c for c in use if c.endswith("Profile_ID")][0]; got = []; kinds = set()
    for t in it:
        t = t[t[pid].notna() & t[NAT].str.lower().str.contains(ROLES, na=False)]; kinds |= set(t[NAT])
        got.append(pd.DataFrame({"id": t[pid], "npi": npi(t[pid], t.get("Covered_Recipient_NPI")), "co": t[CO]}).drop_duplicates())
    g = pd.concat(got).drop_duplicates(); linked = g.dropna(subset=["npi"]).id.nunique() / g.id.nunique()
    companies = g.dropna(subset=["npi"]).groupby("npi").co.nunique()
    k = range(1, 6)
    use, it = chunks(src, "RSRCH", y, lambda c: pick(c, *[f"Principal_Investigator_{i}_{x}" for i in k for x in ("Profile_ID", "NPI")]), 200000)
    pis, ids = set(), set()
    for t in it:
        for i in k:
            c = f"Principal_Investigator_{i}_Profile_ID"; r = t[t[c].notna()]; n = npi(r[c], r.get(f"Principal_Investigator_{i}_NPI")); ids |= set(r[c]); pis |= set(n.dropna())
    ix = sorted(set(companies.index) | pis); d = pd.DataFrame({"npi": ix}); d["is_pi"] = d.npi.isin(pis).astype(int); d["n_companies"] = d.npi.map(companies).fillna(0).astype(int)
    d.to_csv(Path(out) / f"influence_{y}.csv", index=False)
    return f"{y}: {len(companies)} physicians paid for expertise ({100 * linked:.1f}% of profiles linked to an NPI), {len(pis)} investigators from {len(ids)} profiles; types {sorted(x[:45] for x in kinds)}"
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        for m in ex.map(year, [(sys.argv[1], sys.argv[2], y) for y in ([int(x) for x in sys.argv[3:]] or sorted({v[0] - 1 for v in LAUNCHES.values()}))]): print(m, flush=True)
