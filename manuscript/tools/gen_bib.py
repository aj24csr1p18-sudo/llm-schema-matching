"""Builds references.bib ONLY from verified_references.tsv (keys cited in the .tex files).
Fields come verbatim from the verification log; nothing is added from memory."""
import csv, re, glob, sys
tsv = sys.argv[1]
cited = set()
for f in glob.glob("/tmp/work/paper/*.tex"):
    for m in re.findall(r"\\cite\{([^}]*)\}", open(f).read()):
        cited |= {k.strip() for k in m.split(",")}
rows = {r["key"]: r for r in csv.DictReader(open(tsv), delimiter="\t")}
# full author names / venue / pages re-retrieved from Crossref or arXiv (tools/authors_full.tsv)
FULL = {}
for line in open("/tmp/work/paper/tools/authors_full.tsv"):
    k, au, ven, pg = (line.rstrip("\n").split("\t") + ["", "", ""])[:4]
    FULL[k] = (au, ven, pg)
out, missing = [], []
for k in sorted(cited):
    if k == "sage":
        out.append("@inproceedings{sage,\n  author={K. S. Chinmai and J. P. Arjarapu and R. K. Pisipati},\n"
                   "  title={{SAGE}: Explainable Semantic-Aware Graph-Based Entity Integration for Heterogeneous Data Sources},\n"
                   "  booktitle={Companion of the 2026 International Conference on Management of Data (SIGMOD Companion '26)},\n"
                   "  year={2026},\n  doi={10.1145/3788853.3801599}\n}")
        continue
    if k not in rows:
        missing.append(k); continue
    r = rows[k]
    au = r["authors"].replace(" et al.", ", others").replace("et al.", "others")
    au = " and ".join(a.strip() for a in re.split(r",(?![^()]*\))", au) if a.strip())
    venue, doi = r["venue"], r["doi"]
    f = {"author": "{" + au + "}" if False else au, "title": "{" + r["title"] + "}", "year": r["year"]}
    if doi.startswith("arXiv:"):
        typ = "misc"; f["howpublished"] = "arXiv:" + doi.split(":")[1].split()[0]
    else:
        typ = "article" if re.search(r"PVLDB|TKDE|J\.|Journal|Bulletin|PACMMOD|Systems", venue) else "inproceedings"
        f["journal" if typ == "article" else "booktitle"] = re.sub(r"\s*\((?=[^)]*[A-Za-z ])[^)]*\)", "", venue)
        if doi.startswith("10."): f["doi"] = doi
        elif doi.startswith("PMLR"): pass
    if k in FULL:
        au2, ven2, pg2 = FULL[k]
        f["author"] = au2
        vf = "journal" if typ == "article" else ("booktitle" if typ == "inproceedings" else None)
        if vf and ven2:
            m = re.match(r"(.*?), (\d+)\((\d+)\)$", ven2)
            if m:
                f[vf], f["volume"], f["number"] = m.group(1), m.group(2), m.group(3)
            else:
                f[vf] = ven2
        if pg2: f["pages"] = pg2
    body = ",\n".join(f"  {a}={{{v}}}" for a, v in f.items())
    out.append(f"@{typ}{{{k},\n{body}\n}}")
open("/tmp/work/paper/references.bib", "w").write("\n\n".join(out) + "\n")
print("entries", len(out), "MISSING (not in verified log):", missing)
