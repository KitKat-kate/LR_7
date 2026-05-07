import numpy as np
from sklearn import cluster, covariance
import matplotlib.pyplot as plt

# 1. Словник компаній (вбудований, щоб не залежати від зовнішнього JSON)
company_symbols_map = {
    "TOT": "Total", "XOM": "ExxonMobil", "CVX": "Chevron", "COP": "ConocoPhillips", 
    "VLO": "Valero Energy", "MSFT": "Microsoft", "IBM": "IBM", "TWX": "Time Warner", 
    "ADBE": "Adobe", "CSCO": "Cisco", "SAP": "SAP", "ORCL": "Oracle", "AAPL": "Apple", 
    "GOOG": "Google", "AMZN": "Amazon", "EBAY": "eBay", "INTC": "Intel", "AMD": "AMD"
}

# Сортуємо та отримуємо назви
symbols, names = np.array(sorted(company_symbols_map.items())).T

# 2. Генерація синтетичних даних котирувань 
# (імітація різниці між відкриттям та закриттям для 23 компаній на 1000 днів)
np.random.seed(42)
variation = np.random.randn(1000, len(symbols))

# 3. Нормалізація даних
variation /= variation.std(axis=0)

# 4. Створення моделі графа (GraphicalLassoCV)
# Вона знаходить зв'язки між компаніями
edge_model = covariance.GraphicalLassoCV()
edge_model.fit(variation)

# 5. Кластеризація на основі поширення подібності (Affinity Propagation)
# Використовуємо матрицю коваріації як міру подібності
_, labels = cluster.affinity_propagation(edge_model.covariance_, random_state=0)
n_labels = labels.max()

# 6. Виведення результатів у термінал
print("\nРезультати кластеризації фондового ринку:")
print("-" * 40)
for i in range(n_labels + 1):
    cluster_names = names[labels == i]
    if len(cluster_names) > 0:
        print(f"Підгрупа {i+1}: {', '.join(cluster_names)}")

# 7. Візуалізація (опціонально)
plt.figure(figsize=(10, 6))
plt.title("Кластеризація компаній (Affinity Propagation)")
for i in range(n_labels + 1):
    plt.scatter(np.ones(sum(labels==i)) * i, np.where(labels==i)[0], label=f"Група {i+1}")
plt.xlabel("Номер підгрупи")
plt.ylabel("Індекс компанії")
plt.show()