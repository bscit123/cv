import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = np.array([[15,39],[16,81],[17,6],[18,77],[19,40],[20,80]])

k = KMeans(n_clusters=3)
k.fit(data)

plt.scatter(data[:,0], data[:,1], c=k.labels_)
plt.scatter(k.cluster_centers_[:,0], k.cluster_centers_[:,1], marker='X')

plt.show()
