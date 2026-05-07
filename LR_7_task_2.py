import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import pairwise_distances_argmin

# Завантажуємо вбудований набір даних Iris
iris = load_iris()
X = iris['data']    # Ознаки: довжина/ширина чашолистка та пелюстки
y = iris['target']  # Реальні мітки класів (для порівняння)

# Створюємо об'єкт KMeans. Хоча в Iris 3 види квітів, спробуємо знайти 3 кластери
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, max_iter=300, random_state=0)
# Навчаємо модель KMeans на вхідних даних X
kmeans.fit(X)
# Прогнозуємо приналежність кожної точки до одного з 3-х кластерів
y_kmeans = kmeans.predict(X)

# Візуалізуємо результати кластеризації за першими двома ознаками
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis') # Малюємо точки, колір залежить від кластера

# Знаходимо центри кластерів (центроїди)
centers = kmeans.cluster_centers_
# Відображаємо центроїди великими напівпрозорими чорними точками
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, alpha=0.5)
plt.title("Кластеризація Iris (K-Means)")
plt.show()

# Функція для ручної реалізації алгоритму пошуку кластерів
def find_clusters(X, n_clusters, rseed=2):
    # Випадковий вибір початкових центрів із точок набору даних
    rng = np.random.RandomState(rseed)
    i = rng.permutation(X.shape[0])[:n_clusters]
    centers = X[i]
    
    while True:
        # Призначаємо мітки кожній точці на основі найближчого центру
        labels = pairwise_distances_argmin(X, centers)
        
        # Обчислюємо нові центри як середнє арифметичне точок кожного кластера
        new_centers = np.array([X[labels == i].mean(0) for i in range(n_clusters)])
        
        # Перевіряємо, чи стабілізувалися центри (якщо не змінюються — виходимо з циклу)
        if np.all(centers == new_centers):
            break
        centers = new_centers
    return centers, labels

# Тестування ручної функції з різними початковими значеннями (rseed)
centers, labels = find_clusters(X, 3)
plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=labels, s=50, cmap='viridis')
plt.title("Ручна кластеризація (rseed=2)")

# Порівняння з вбудованим KMeans (швидкий спосіб fit_predict)
labels_fast = KMeans(3, random_state=0).fit_predict(X)
plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=labels_fast, s=50, cmap='viridis')
plt.title("Результат KMeans.fit_predict")
plt.show()