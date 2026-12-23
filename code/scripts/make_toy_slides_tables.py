"""Turns results/toy/toy_example.json into LaTeX snippets for the slides (no hand-copied numbers)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msm import agent
d = json.load(open("results/toy/toy_example.json")); O = sys.argv[1]
esc = lambda s: str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
gold = set(d["gold"])
def w(name, txt): open(os.path.join(O, name), "w").write(txt)
# score matrices
for key, v in d["scores"].items():
    L = [r"\begin{tabular}{l" + "r" * len(v["cols"]) + "}", r"\toprule", " & " + " & ".join(r"\texttt{" + esc(c) + "}" for c in v["cols"]) + r"\\", r"\midrule"]
    for r, row in zip(v["rows"], v["score"]):
        cells = []
        for c, x in zip(v["cols"], row):
            t = f"{x:.3f}"
            cells.append(r"\textbf{" + t + "}" if x >= d["tau"] else r"\textcolor{gray}{" + t + "}")
        L.append(r"\texttt{" + esc(r) + "} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w(f"scores_{key.replace('~', '_')}.tex", "\n".join(L))
# links before / after
def links_tab(links, probs=None):
    L = [r"\begin{tabular}{ll" + ("r" if probs else "") + "}", r"\toprule", "Link & Correct?" + (r" & $P(\text{match})$" if probs else "") + r"\\", r"\midrule"]
    for l in links:
        ok = l in gold
        L.append(r"\texttt{" + esc(l) + "} & " + (r"\textcolor{green!50!black}{yes}" if ok else r"\textcolor{red}{\textbf{no}}") + (f" & {probs[l]:.3f}" if probs else "") + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]; return "\n".join(L)
w("links_network.tex", links_tab(d["network"]["links"]))
w("links_final.tex", links_tab(d["agent"]["links"], d["final_prob"]))
# trace
e, c = d["eps_dev"], d["calibrator"]["coef"]
L = [r"\begin{tabular}{rlrcr}", r"\toprule", r"Call & Pair asked & Score $s$ & LLM verdict & Updated $s'$\\", r"\midrule"]
for t in d["agent"]["trace"]:
    s2 = agent._soft(t["score"], bool(t["verdict"]), e, c) if t["verdict"] is not None else t["score"]
    L.append(f"{t['step']} & " + r"\texttt{" + esc(t['a'] + ' -- ' + t['b']) + "} & " + f"{t['score']:.3f} & " + ("MATCH" if t["verdict"] else "NO-MATCH") + f" & {s2:.3f}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]; w("trace.tex", "\n".join(L))
# key numbers as macros
P = d["network"]["prf"]; A = d["agent"]["prf"]
m = {"tau": f"{d['tau']:.2f}", "calc": f"{c:.2f}", "fpr": f"{e[0]:.3f}", "fnr": f"{e[1]:.3f}",
     "fbefore": f"{P['f1']:.3f}", "pbefore": f"{P['precision']:.3f}", "fafter": f"{A['f1']:.3f}", "pafter": f"{A['precision']:.3f}",
     "budget": str(d["agent"]["budget"]), "npredbefore": str(P["n_pred"]), "npredafter": str(A["n_pred"]), "ngold": str(P["n_gold"])}
w("numbers.tex", "\n".join(r"\newcommand{\toy" + k + "}{" + v + "}" for k, v in m.items()))
# one card + answer (the pair that fixed the error)
ask = [a for a in d["agent"]["asks"] if a["pair"] == "S1.phone -- S2.amount_due"][0]
w("card.tex", r"\begin{verbatim}" + "\n" + ask["card"].replace("Question: ", "Question:\n") + "\n" + r"\end{verbatim}")
w("answer.tex", r"\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{0.6\linewidth}@{}}" + "\n"
  + r"\texttt{match} & " + ("true" if ask["verdict"] else "false") + r"\\" + "\n"
  + r"\texttt{confidence} & " + f"{ask['confidence']}" + r"\\" + "\n"
  + r"\texttt{cited\_evidence} & " + esc(", ".join(ask["cited"])) + r"\\" + "\n"
  + r"\texttt{reason} & ``" + esc(ask["reason"]) + r"''\\" + "\n" + r"\end{tabular}")
print("ok")
