import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap

# --- 1. Setup Data (Required before plotting) ---
# X represents features (e.g., Height, Weight)
X = np.array([
    [2.0, 1.0], [1.5, 0.5], [3.0, 2.0], [3.5, 1.5],  # Class 0 points
    [7.0, 6.0], [7.5, 6.5], [6.5, 5.0], [8.0, 7.0]   # Class 1 points
])

# y represents the class labels (0 or 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# --- 2. The Code Snippet from Section 4.2 ---
plt.figure(figsize=(6, 4))

# Scatter plot: X-axis is feature 0, Y-axis is feature 1
# c=y colors the points based on their class label
# cmap='bwr' uses a Blue-White-Red color map (Blue for 0, Red for 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(['#FF0000', '#00FF00']), edgecolor='k', s=100)

plt.title("Raw Dataset Distribution")
plt.xlabel("Feature 1 (e.g., Height)")
plt.ylabel("Feature 2 (e.g., Weight)")
plt.grid(True)

# This command actually opens the window to show the plot
plt.show()