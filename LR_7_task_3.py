import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
from itertools import cycle

# 1. Завантаження вхідних даних
# Файл data_clustering.txt має бути у тій же папці, що і цей скрипт
X = np.loadtxt('data_clustering.txt', delimiter=',')

# 2. Оцінка ширини вікна
# Збільшуємо quantile (наприклад, з 0.1 до 0.2), щоб вікно не було нульовим
bandwidth_X = estimate_bandwidth(X, quantile=0.2, n_samples=len(X))

# Додаємо перевірку: якщо bandwidth нульовий, ставимо невелике значення вручну
if bandwidth_X <= 0:
    bandwidth_X = 1.0 

# 3. Навчання моделі
meanshift_model = MeanShift(bandwidth=bandwidth_X, bin_seeding=True)
meanshift_model.fit(X)

# 4. Витягування центрів кластерів та їх кількості
cluster_centers = meanshift_model.cluster_centers_
labels = meanshift_model.labels_
num_clusters = len(np.unique(labels))

print(f"Кількість кластерів у вхідних даних: {num_clusters}")
print("\nКоординати центрів кластерів:")
print(cluster_centers)

# 5. Візуалізація результатів
plt.figure(figsize=(10, 7))
markers = cycle('o*xvs')

for i, marker in zip(range(num_clusters), markers):
    # Відображаємо точки, що належать до поточного кластера
    plt.scatter(X[labels==i, 0], X[labels==i, 1], marker=marker, color='black', s=50)
    
    # Відображаємо центр поточного кластера (великою червоною крапкою)
    cluster_center = cluster_centers[i]
    plt.plot(cluster_center[0], cluster_center[1], marker='o', 
             markerfacecolor='red', markeredgecolor='black', 
             markersize=15)

plt.title('Кластеризація методом зсуву середнього (Mean Shift)')
plt.xlabel('Ознака 1')
plt.ylabel('Ознака 2')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()