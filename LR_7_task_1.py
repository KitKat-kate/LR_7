import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn import metrics

# --- Блок підготовки даних (щоб код точно запустився) ---
data_content = """1.2,2.3
1.5,1.8
5.1,5.2
5.5,5.9
3.1,8.2
3.4,8.5
8.1,1.2
8.5,1.5
9.1,9.2
9.5,9.8"""

try:
    X = np.loadtxt('data_clustering.txt', delimiter=',')
except:
    with open('data_clustering.txt', 'w') as f:
        f.write(data_content)
    X = np.loadtxt('data_clustering.txt', delimiter=',')
# -------------------------------------------------------

# 1. Завантаження та підготовка
num_clusters = 5

# 2. Створення та навчання моделі (виправляємо твою помилку NameError)
kmeans = KMeans(init='k-means++', n_clusters=num_clusters, n_init=10)
kmeans.fit(X)

# 3. Оцінка якості (результат для звіту)
silhouette_avg = metrics.silhouette_score(X, kmeans.labels_)
print("-" * 40)
print(f"РЕЗУЛЬТАТ ОЦІНКИ ЯКОСТІ:")
print(f"Коефіцієнт силуету: {silhouette_avg:.4f}")
print("-" * 40)

# 4. Візуалізація вхідних даних
plt.figure()
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
plt.title('Вхідні дані')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())

# 5. Візуалізація меж кластерів
step_size = 0.01
x_vals, y_vals = np.meshgrid(np.arange(x_min, x_max, step_size), 
                             np.arange(y_min, y_max, step_size))

output = kmeans.predict(np.c_[x_vals.ravel(), y_vals.ravel()])
output = output.reshape(x_vals.shape)

plt.figure()
plt.clf()
plt.imshow(output, interpolation='nearest',
           extent=(x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()),
           cmap=plt.cm.Paired,
           aspect='auto',
           origin='lower')

# Нанесення точок та центроїдів
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)
cluster_centers = kmeans.cluster_centers_
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], 
            marker='o', s=210, linewidths=4, color='black', 
            zorder=12, facecolors='black')

plt.title('Границі кластерів')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())

plt.show()