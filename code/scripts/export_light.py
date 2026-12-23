"""Export everything the LLM agent runs need from the raw Valentine tables (column profiles, column names,
gold identities) for the dev networks and the test networks, so the Claude run can be done on another machine
without the 3.5 GB raw data. Output: light/networks.pkl. Use with MSM_LIGHT=light/networks.pkl."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from msm.data import Table
from msm.profile import profile_table
from scripts.run_network import networks

SPEC = {("TPC-DI", 5): [0, 1, 2], ("ChEMBL", 5): range(5), ("ChEMBL", 10): range(5),
        ("OpenData", 5): range(5), ("OpenData", 10): range(5)}
out = {}
for (d, k), seeds in SPEC.items():
    for kk, s, net in networks(d, "all", [k], list(seeds)):
        light = []
        for i, t in enumerate(net):
            lt = Table(name=t.name, df=pd.DataFrame(columns=list(t.df.columns)), identity=t.identity)
            lt.prof = profile_table(f"S{i+1}", t.df)
            light.append(lt)
        out[(d, kk, s)] = light
        print(d, kk, s, flush=True)
os.makedirs("light", exist_ok=True)
pickle.dump(out, open("light/networks.pkl", "wb"))
print("saved", len(out))
