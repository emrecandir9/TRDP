import time, numpy as np
from common_index import *
d = load_data()
tr, te = split(d, 1)
t = time.time(); s = encode(d["emb"]["dinov2"], tr, 8, True); w = train_layer(s, tr, 300, 0)
a = evidence(w, d["attached"], tr, 300); print("time", time.time()-t, len(tr), len(w))
pm = d["paper"][te]; print("test AUC paper displays", auc(a[te][pm], d["attached"][te][pm]))
print(by_cond(a, te, d)[0])
