import numpy as np
from sklearn.linear_model import LogisticRegression

x = [[2],[4],[6],[8],[10]]
y = [0,0,1,1,1]

m = LogisticRegression().fit(x,y)

print(m.predict([[5]]))
print(m.predict_proba([[5]]))
