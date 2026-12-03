#!/usr/bin/env python3
"""Build dataset manifest + reference-value metadata for the Cordeau et al. (2001) PVRPTW set.

Stdlib only.  Run from the project root:
    python3 -I benchmarks/tools/build_manifest.py

Inputs (already downloaded, see benchmarks/README.md):
  benchmarks/instances/cordeau2001_pvrptw/prNN.txt                  (copies of http://neumann.hec.ca/chairedistributique/data/pvrptw/new/prNN)
  benchmarks/sources/refs_download2/cirrelt-2011-61.extracted.txt   (PDFKit text of CIRRELT-2011-61, Vidal et al. tech report)
Outputs:
  benchmarks/manifest.json
  benchmarks/references/pvrptw_references.json
"""
import hashlib, json, os, re, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
BENCH = os.path.join(ROOT, "benchmarks")
INST_DIR = os.path.join(BENCH, "instances", "cordeau2001_pvrptw")
RETRIEVED = "2026-11-30"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def header(path):
    with open(path) as f:
        lines = [l for l in f.read().split("\n")]
    typ, m, n, t = map(int, lines[0].split()[:4])
    DQ = [tuple(map(float, lines[1 + k].split())) for k in range(t)]
    rows = [l.split() for l in lines[1 + t:] if l.strip()]
    tw = [float(r[-1]) - float(r[-2]) for r in rows[1:]]
    return dict(type=typ, m=m, n=n, t=t, D=DQ[0][0], Q=DQ[0][1],
                depot_tw=[float(rows[0][-2]), float(rows[0][-1])],
                mean_tw_width=round(sum(tw) / len(tw), 2))


def parse_table2(txt_path):
    """Parse Table 2 'Results on Cordeau et al. (2001) PVRPTW instances' rows."""
    txt = open(txt_path, encoding="utf-8").read()
    start = txt.index("Table 2: Results on Cordeau et al. (2001) PVRPTW instances")
    end = txt.index("Avg Gap to BKS", start)
    block = txt[start:end]
    rows = {}
    for line in block.split("\n"):
        mo = re.match(r"^(p\d\d[ab])\s+(.*)$", line.strip())
        if not mo:
            continue
        toks = mo.group(2).split()
        n, m, t = int(toks[0]), int(toks[1]), int(toks[2])
        vals = [float(x) for x in toks[3:]]
        # columns: CLM(1 run), PR08(best X), CM-8P(avg10), CM-64P(avg5), HGSADC avg10, HGSADC best10,
        #          T(min), prev BKS, HGSADC all exp.
        assert len(vals) == 9, (line, vals)
        rows[mo.group(1)] = dict(n=n, m=m, t=t, CLM_1run=vals[0], PR08_best=vals[1], CM8P_avg10=vals[2],
                                 CM64P_avg5=vals[3], HGSADC_avg10=vals[4], HGSADC_best10=vals[5],
                                 HGSADC_time_min=vals[6], prev_BKS=vals[7], HGSADC_all_exp=vals[8])
    return rows


def main():
    files = sorted(f for f in os.listdir(INST_DIR) if f.endswith(".txt"))
    manifest = {
        "schema_version": "data-manifest/1",
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "datasets": [],
        "archives": [],
    }
    for path, url, note in [
        ("benchmarks/sources/vidal_zip/vidal_benchmark.zip", "https://w1.cirrelt.ca/~vidalt/resources/Vidal_al13_C&OR_benchmark.zip",
         "Vidal et al. 2013 large PVRPTW/MDVRPTW/SDVRPTW instances (360-960 customers); not used in production"),
        ("benchmarks/sources/refs_download/UHGS_EC.pdf", "https://w1.cirrelt.ca/~vidalt/resources/UHGS_EC.pdf",
         "Electronic companion of Vidal et al. (2014, EJOR) UHGS; contains NO Cordeau-2001 PVRPTW table"),
        ("benchmarks/sources/refs_download2/cirrelt-2011-61.pdf", "https://www.cirrelt.ca/documentstravail/cirrelt-2011-61.pdf",
         "CIRRELT-2011-61 technical report version of Vidal, Crainic, Gendreau, Prins (2013, C&OR); Table 2 = PVRPTW refs"),
    ]:
        full = os.path.join(ROOT, path)
        if os.path.exists(full):
            manifest["archives"].append(dict(path=path, url=url, sha256=sha256(full), bytes=os.path.getsize(full),
                                             retrieved=RETRIEVED, note=note))
    for f in files:
        full = os.path.join(INST_DIR, f)
        h = header(full)
        name = f[:-4]
        manifest["datasets"].append(dict(
            instance=name, path=os.path.relpath(full, ROOT), sha256=sha256(full), bytes=os.path.getsize(full),
            source_url=f"http://neumann.hec.ca/chairedistributique/data/pvrptw/new/{name}", retrieved=RETRIEVED,
            **h))
    with open(os.path.join(BENCH, "manifest.json"), "w") as fo:
        json.dump(manifest, fo, indent=1)

    table = parse_table2(os.path.join(BENCH, "sources", "refs_download2", "cirrelt-2011-61.extracted.txt"))
    refs = {
        "schema_version": "pvrptw-references/1",
        "source": {
            "document": "Vidal T., Crainic T.G., Gendreau M., Prins C. 'A hybrid genetic algorithm with adaptive diversity "
                        "management for a large class of vehicle routing problems with time windows'. CIRRELT-2011-61 "
                        "(technical-report version of Computers & Operations Research 40(1):475-489, 2013), Table 2.",
            "url": "https://www.cirrelt.ca/documentstravail/cirrelt-2011-61.pdf",
            "retrieved": RETRIEVED,
            "caveat": "Values transcribed programmatically from PDF text of the technical report; the published C&OR "
                      "version was not accessible (paywall) and was not cross-checked. Later literature may contain "
                      "improved best-known values; none were verified here.",
        },
        "objective_definition": "Total travel distance (Euclidean, double precision, no rounding) over all days; "
                                 "fixed per-day fleet limit m; route duration (return time - departure time, "
                                 "departure time free >= depot opening) <= D; load <= Q; service start within "
                                 "[e_i, l_i] with waiting allowed; return to depot by depot closing time; each "
                                 "customer visited on exactly the days of one allowed pattern.",
        "precision": "2 decimals as printed",
        "reference_rule": "reference_value = min(prev_BKS, HGSADC_all_exp). Category: best_known_feasible_published "
                          "(not proven optimal).",
        "instance_mapping_rule": "Table rows pNNa -> file prNN (NN=01..10, narrow time windows); pNNb -> file pr(NN+10) "
                                 "(wide time windows). Inferred from n, t, m and time-window width (b-set costs are lower, "
                                 "consistent with wider windows).",
        "instances": {},
    }
    for f in files:
        name = f[:-4]
        k = int(name[2:])
        label = f"p{k:02d}a" if k <= 10 else f"p{k-10:02d}b"
        h = header(os.path.join(INST_DIR, f))
        row = table.get(label)
        entry = dict(table_label=label, n_file=h["n"], m_file=h["m"], t_file=h["t"])
        if row is None:
            entry.update(status="missing")
        else:
            fleet_match = (row["n"] == h["n"] and row["t"] == h["t"] and row["m"] == h["m"])
            ref = min(row["prev_BKS"], row["HGSADC_all_exp"])
            entry.update(table_row=row, reference_value=ref, reference_category="best_known_feasible_published",
                         fleet_match=fleet_match,
                         directly_comparable=fleet_match,
                         note=None if fleet_match else
                         f"Table 2 lists m={row['m']} but the instance file has m={h['m']}; reference not directly "
                         f"comparable (different fleet limit). Excluded from gap reporting.")
        refs["instances"][name] = entry
    with open(os.path.join(BENCH, "references", "pvrptw_references.json"), "w") as fo:
        json.dump(refs, fo, indent=1)
    for name, e in refs["instances"].items():
        print(name, e["table_label"], e.get("reference_value"), "fleet_match=", e.get("fleet_match"))


if __name__ == "__main__":
    main()
