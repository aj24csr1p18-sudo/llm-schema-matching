"""Recompute, from the stored result files, every number shown in the parameter-explanation slides.
Writes LaTeX macros and data files to the directory given as the first argument."""
import csv, collections, json, math, sys, os
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sig = lambda z: 1 / (1 + math.exp(-z)); lg = lambda p: math.log(p / (1 - p))
M = {}
# tau: dev grid, network decision, mean F1 and number of predicted links per tau
rows = list(csv.DictReader(open("results/network/dev_grid_ours_evid_all.csv")))
f1 = collections.defaultdict(list); npred = collections.defaultdict(int); nets = set()
for r in rows:
    if r["decision"] != "network": continue
    t = round(float(r["tau"]), 2); f1[t].append(float(r["f1"])); npred[t] += int(r["n_pred"]); nets.add((r["k"], r["seed"]))
mean = {t: sum(v) / len(v) for t, v in f1.items()}
with open(f"{out}/tau_curve.dat", "w") as f:
    f.write("tau f1\n"); [f.write(f"{t} {mean[t]:.4f}\n") for t in sorted(mean)]
best = max(mean.values()); ties = sorted(t for t in mean if abs(mean[t] - best) < 1e-12)
taus = json.load(open("results/network/tau_ours_evid_all.json"))
pw = collections.defaultdict(list)
for r in rows:
    if r["decision"] == "pairwise": pw[round(float(r["tau"]), 2)].append(float(r["f1"]))
M.update(tau=taus["network"][0], taupw=taus["pairwise"][0], taunets=len(nets), taubest=f"{best:.3f}",
         tieslo=ties[0], tieshi=ties[-1], nties=len(ties), npredplateau=npred[ties[0]],
         npredhi=npred[0.5], fhalf=f"{mean[0.5]:.3f}", fsix=f"{mean[0.6]:.3f}", pwbest=f"{max(sum(v)/len(v) for v in pw.values()):.3f}",
         gridlo=min(mean), gridhi=max(mean), gridn=len(mean))
# calibrator
cal = json.load(open("results/agent_sim2/calib_ours_evid_all.json"))["calibrator"]; c, b = cal["coef"], cal["intercept"]
M.update(c=f"{c:.2f}", b=f"{b:.3f}", shalf=f"{sig(-b / c):.3f}")
with open(f"{out}/calib_table.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * 8 + "}\\toprule\nScore $s$")
    S = [0.1, 0.18, 0.3, 0.5, 0.643, 0.7, 0.8, 0.9]
    f.write("".join(f" & {s}" for s in S) + "\\\\\n$P(\\text{match})$" + "".join(f" & {sig(c*lg(s)+b):.3f}" for s in S) + "\\\\\\bottomrule\\end{tabular}\n")
band = json.load(open("results/calibration/abstain_thresholds_dev.json"))["0.95"]
M.update(bandlo=band["lo"], bandhi=band["hi"], bandcov=f"{band['dev_coverage']:.3f}",
         bandslo=f"{sig((lg(band['lo'])-b)/c):.3f}", bandshi=f"{sig((lg(band['hi'])-b)/c):.3f}")
# error rates
d = json.load(open("results/agent_llm/devpolicy_qwen2.5-14b-instruct-q4_k_m_v2.json")); n = d["network"]; meta = d["_meta"]
fp, fn = n["fpr_smoothed"], n["fnr_smoothed"]
M.update(nver=n["n"], neg=n["neg"], pos=n["pos"], fpc=n["fp"], fnc=n["fn"], fp=f"{fp:.3f}", fn=f"{fn:.3f}",
         fpraw=f"{n['fp']/n['neg']:.3f}", fnraw=f"{n['fn']/n['pos']:.3f}", devbudget=meta["dev_budget"], devnets=len(meta["dev_seeds"]) * len(meta["ks"]),
         devk=meta["ks"][0])
lp, lm = math.log((1 - fn) / fp), math.log(fn / (1 - fp))
M.update(lp=f"{lp:.3f}", lm=f"{lm:.3f}", lpc=f"{lp/c:.3f}", lmc=f"{lm/c:.3f}", ratio=f"{abs(lm)/lp:.1f}")
# toy trace recomputed
toy = json.load(open("results/toy/toy_example.json"))
assert abs(toy["tau"] - M["tau"]) < 1e-12 and abs(toy["calibrator"]["coef"] - c) < 1e-12 and abs(toy["eps_dev"][0] - fp) < 1e-12
with open(f"{out}/trace_recomputed.tex", "w") as f:
    f.write("\\begin{tabular}{rlrlrr}\\toprule\nCall & Pair & $s$ & Verdict & $\\mathrm{logit}(s)+\\lambda/c$ & $s'$\\\\\\midrule\n")
    for i, a in enumerate(toy["agent"]["asks"], 1):
        s = a["score_before"]; v = a.get("match", a.get("verdict"))
        sh = lp / c if v else lm / c; z = lg(s) + sh
        f.write(f"{i} & \\texttt{{{a['pair'].replace('_','\\_')}}} & {s:.3f} & {'MATCH' if v else 'NO-MATCH'} & ${lg(s):.3f}{sh:+.3f}={z:.3f}$ & {sig(z):.3f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
with open(f"{out}/params.tex", "w") as f:
    for k, v in M.items(): f.write(f"\\newcommand{{\\p{k}}}{{{v}}}\n")
json.dump(M, open(f"{out}/params.json", "w"), indent=1)
print(json.dumps(M, indent=1))
