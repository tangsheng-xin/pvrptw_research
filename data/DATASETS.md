# Datasets and reference values

Retrieved 2026-11-30. Checksums (SHA-256) for every file are in `data/manifest.json` (regenerate with
`python3 -I tools/build_data_manifest.py`).

## Instances used: Cordeau, Laporte & Mercier (2001) PVRPTW set (20 instances)

* Source: `http://neumann.hec.ca/chairedistributique/data/pvrptw/new/prNN` (NN = 01..20), copied unchanged to
  `data/instances/cordeau2001_pvrptw/prNN.txt`. Raw downloads kept in `data/cordeau_download/`.
* Format: `data/cordeau_download/README.TXT` (type 5 = PVRPTW). Header `type m n t`, then `t` lines `D Q`
  (max route duration, capacity), then `i x y d q f a list e l` per node; visit combinations are decimal codes
  of a `t`-bit string with **day 1 = left-most bit**.
* Interpretation (matches Vidal et al. 2013, §2, and Cordeau et al. 2001):
  Euclidean distances in double precision (no rounding), travel time = distance, waiting allowed, service start
  within `[e_i, l_i]`, return to depot by `l_0 = 1000`, route duration (return − departure, departure free ≥ 0,
  includes service and waiting) ≤ `D`, at most `m` vehicles per day, load ≤ `Q`, each customer visited on
  exactly the days of one allowed pattern. Objective: total distance (no fleet-size term).
* Structure: pr01–pr10 narrow time windows (90–179), pr11–pr20 wide (180–359); 4 days (pr01–06, pr11–16) or
  6 days (pr07–10, pr17–20); 48–288 customers.

## Reference values

`data/references/pvrptw_references.json` — Table 2 of Vidal, Crainic, Gendreau & Prins, CIRRELT-2011-61
(technical-report version of the 2013 *Computers & OR* paper), `https://www.cirrelt.ca/documentstravail/cirrelt-2011-61.pdf`
(text extracted with macOS PDFKit, `tools/pdftext.swift`; extracted text stored next to the PDF).

* `reference_value = min(previous BKS, HGSADC best over all experiments)`; category
  **best-known feasible (published)** — none is a proven optimum. Precision: 2 decimals.
* Mapping `pNNa → prNN`, `pNNb → pr(NN+10)` inferred from n, t, m and window width.
* **pr17–pr20: Table 2 lists m = 5/10/15/20 but the files have m = 4/8/12/16.** These references are marked
  `directly_comparable=false` and are excluded from all gap reporting.
* The published C&OR version was not accessible (paywall) and was not cross-checked; newer literature may
  contain improved values that were not verified.
* `https://w1.cirrelt.ca/~vidalt/resources/UHGS_EC.pdf` (UHGS electronic companion) was checked: it contains
  **no** Cordeau-2001 PVRPTW table (only MDPVRPTW etc.), so it is not used as a reference source.

## Other archives inspected (not used for experiments)

* `https://w1.cirrelt.ca/~vidalt/resources/Vidal_al13_C&OR_benchmark.zip` (sha256 in manifest): the *new*
  large PVRPTW/MDVRPTW/SDVRPTW instances of Vidal et al. 2013 (360–960 customers). Their references are
  given only in Table 8 of the paper and the instances are much larger than our budgets; not used.
* Pirkwieser & Raidl (2009) PVRPTW instances: not obtained; the paper reports only group averages and uses
  truncated distances and no duration limit — not directly comparable.

## Small published instances for Algorithm 2 (20–50 customers)

Only **pr01** and **pr11** (48 customers, 4 days, m = 3) satisfy the 20–50 range with published references.
pr01 is the tuning/development instance, pr11 the held-out instance; pr07 (72 customers) is reported as an
auxiliary held-out instance outside the preferred range. No smaller *published* PVRPTW instances with
reference values were found; synthetic planted instances are used only for Stage-1 correctness checks.
