"""Lists every decimal number in the manuscript text that does not appear (at the printed precision) in the
generated tables/outputs. Each listed number must be justified manually in the audit report."""
import re, glob
corpus = ""
for f in glob.glob("/tmp/work/paper/tables/*") + glob.glob("/tmp/work/repo/results/**/*.json", recursive=True) + glob.glob("/tmp/work/repo/results/gdc/*tests.csv") + glob.glob("/tmp/work/repo/results/calibration/*.csv") + glob.glob("/tmp/work/repo/results/agent_llm/shift_diagnostic*.csv"):
    corpus += open(f).read() + "\n"
nums_corpus = set()
for x in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", corpus):
    try: v = float(x)
    except: continue
    for d in range(0, 5):
        nums_corpus.add(f"{v:.{d}f}"); nums_corpus.add(f"{abs(v):.{d}f}")
for f in sorted(glob.glob("/tmp/work/paper/sec_*.tex") + ["/tmp/work/paper/abstract.tex"]):
    txt = re.sub(r"\\input\{[^}]*\}|\\label\{[^}]*\}|\\ref\{[^}]*\}|\\cite\{[^}]*\}", "", open(f).read())
    miss = [n for n in re.findall(r"(?<![\w.])\d+\.\d+", txt) if n not in nums_corpus]
    print(f.split("/")[-1], "UNMATCHED:", sorted(set(miss)))
