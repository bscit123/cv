import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([[1000],[1500],[2000],[2500],[3000]])
y = np.array([150000,200000,250000,300000,350000])

model = LinearRegression().fit(x,y)
print("Predicted Price:", model.predict([[2200]]))
