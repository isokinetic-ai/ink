"""Train on development data only. Export text nodes for standalone C++ replay."""
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

data = np.fromfile(sys.argv[1],np.float32).reshape(-1,13)
model = HistGradientBoostingRegressor(max_iter=24,max_depth=4,max_leaf_nodes=16,
                                      learning_rate=.18,early_stopping=False,random_state=713)
model.fit(data[:,:12],data[:,12])
nodes, roots = [], []
for tree, in model._predictors:
    start = len(nodes)
    roots.append(start)
    for n in tree.nodes:
        if n['is_leaf']:
            nodes.append((-1,0,0,n['value']))
        else:
            nodes.append((n['feature_idx'],start+int(n['left']),start+int(n['right']),n['num_threshold']))
with open(sys.argv[2],'w') as dst:
    print(len(roots),len(nodes),file=dst)
    print(*roots,file=dst)
    for row in nodes:
        print(*row,file=dst)
