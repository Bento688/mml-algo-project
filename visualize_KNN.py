import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap

# --- 1. Dataset Creation ---
# X represents features (e.g., Height, Weight), y represents classes
X = np.array([
    [2.0, 1.0], [1.5, 0.5], [3.0, 2.0], [3.5, 1.5],  # Class 0 (Group A)
    [7.0, 6.0], [7.5, 6.5], [6.5, 5.0], [8.0, 7.0]   # Class 1 (Group B)
])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# --- 2. Feature Scaling ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 3. Initialize and Fit Model (K=3) ---
K = 3
knn = KNeighborsClassifier(n_neighbors=K)
knn.fit(X_scaled, y)

# --- 4. Prediction on Multiple New Points ---
# We define 3 points: one near Class 0, one in the middle, one near Class 1
new_points = np.array([
    [2.5, 2.0], 
    [5.0, 4.0], 
    [6.0, 6.0]
])

# IMPORTANT: Transform new points using the SAME scaler
new_points_scaled = scaler.transform(new_points)
predictions = knn.predict(new_points_scaled)

print("-" * 30)
for i, point in enumerate(new_points):
    print(f"Point {point} -> Predicted Class: {predictions[i]}")
print("-" * 30)

# --- 5. Visualization (Decision Boundary) ---
# Create a mesh grid to plot the decision boundary
h = .02
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Predict for every point in the grid
Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plotting
plt.figure(figsize=(10, 7))

# Plot the background color (decision regions)
plt.pcolormesh(xx, yy, Z, cmap=ListedColormap(['#FFAAAA', '#AAFFAA']), shading='auto')

# Plot training points (Class 0 = Red, Class 1 = Green)
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, 
            cmap=ListedColormap(['#FF0000', '#00FF00']), 
            edgecolor='k', s=100, label='Training Data')

# Plot the new test points as Blue Stars
plt.scatter(new_points_scaled[:, 0], new_points_scaled[:, 1], 
            c='blue', marker='*', s=300, label='Test Points')

plt.title(f"KNN Classification (K={K}) with Multiple Test Points")
plt.xlabel("Feature 1 (Scaled)")
plt.ylabel("Feature 2 (Scaled)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()