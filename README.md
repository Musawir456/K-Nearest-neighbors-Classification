# K-Nearest Neighbors (KNN) Classification

A comprehensive implementation and tutorial on K-Nearest Neighbors (KNN), one of the most intuitive and widely-used machine learning algorithms for classification tasks.

## 📋 Overview

This repository provides complete implementations, explanations, and practical examples of the K-Nearest Neighbors algorithm. KNN is a simple yet powerful non-parametric algorithm that classifies data points based on the majority class of their k nearest neighbors.

## 📁 Repository Structure

```
K-Nearest-neighbors-Classification/
├── knn_classification_tutorial.ipynb    # Comprehensive KNN tutorial
├── knn_examp_digits.ipynb               # Real-world example with digit recognition
└── README.md                            # Documentation
```

## 🎯 What This Repository Covers

- **KNN Fundamentals** - Core concepts and how the algorithm works
- **Distance Metrics** - Euclidean, Manhattan, Minkowski, and more
- **Parameter Tuning** - Finding optimal k values
- **Classification Examples** - Binary and multi-class classification
- **Performance Metrics** - Accuracy, precision, recall, F1-score
- **Real-world Applications** - Digit recognition and pattern classification
- **Optimization Techniques** - Improving KNN efficiency

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- Jupyter Notebook
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn (optional, for visualization)

### Installation

Clone the repository:

```bash
git clone https://github.com/Musawir456/K-Nearest-neighbors-Classification.git
cd K-Nearest-neighbors-Classification
```

Install required dependencies:

```bash
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

### Usage

Launch Jupyter and open the notebooks:

```bash
jupyter notebook
```

Then select:
- `knn_classification_tutorial.ipynb` - For comprehensive KNN tutorial and theory
- `knn_examp_digits.ipynb` - For practical digit classification example

## 📚 Algorithm Fundamentals

### What is K-Nearest Neighbors?

K-Nearest Neighbors is a lazy learning algorithm that classifies data points based on the classes of their k nearest neighbors in the feature space. It's one of the simplest yet most effective algorithms in machine learning.

**Basic Algorithm:**
1. Calculate distance from query point to all training points
2. Sort distances and select k nearest neighbors
3. Count class frequency among k neighbors
4. Assign the most frequent class to query point

### Why Use KNN?

- **Simplicity** - Easy to understand and implement
- **Non-parametric** - Makes no assumptions about data distribution
- **Effective** - Often performs well without tuning
- **Flexible** - Works for both classification and regression
- **Intuitive** - Results are interpretable
- **No Training Phase** - Lazy learning approach
- **Adaptable** - Works with different distance metrics

### How Does KNN Work?

```
Example: Classifying a new flower with k=3

Training Data:
  Point 1: [5.1, 3.5, 1.4] → Setosa
  Point 2: [5.9, 3.0, 4.2] → Versicolor
  Point 3: [6.3, 2.9, 5.6] → Virginica
  Point 4: [5.0, 3.4, 1.5] → Setosa
  Point 5: [7.0, 3.2, 4.7] → Versicolor

Query Point: [5.2, 3.3, 1.5]

Distances:
  → Point 1: 0.17 ✓ (Nearest 1)
  → Point 2: 2.95
  → Point 3: 4.33
  → Point 4: 0.14 ✓ (Nearest 2)
  → Point 5: 2.38 ✓ (Nearest 3)

3 Nearest Neighbors: Setosa, Setosa, Versicolor
Majority Class: Setosa (2 votes vs 1 vote)
Classification: Setosa ✓
```

## 🔧 Distance Metrics

Different distance metrics can significantly impact KNN performance:

### Euclidean Distance (Default)
Most common for continuous features.

**Formula:**
```
d(p, q) = √[(p₁-q₁)² + (p₂-q₂)² + ... + (pₙ-qₙ)²]
```

**Best for:** Continuous numerical features, balanced scales

```python
from sklearn.neighbors import KNeighborsClassifier

# Euclidean distance (default)
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
```

### Manhattan Distance (L1)
Sum of absolute differences.

**Formula:**
```
d(p, q) = |p₁-q₁| + |p₂-q₂| + ... + |pₙ-qₙ|
```

**Best for:** Grid-like data, city block distance

```python
# Manhattan distance
knn = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
```

### Minkowski Distance
Generalization of Euclidean and Manhattan.

**Formula:**
```
d(p, q) = (Σ|pᵢ-qᵢ|^p)^(1/p)
```

**Best for:** Flexible distance metric with tunable parameter

```python
# Minkowski distance with p=3
knn = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=3)
```

### Other Metrics
- **Hamming** - For categorical/binary features
- **Cosine** - For text/sparse data
- **Chebyshev** - Maximum coordinate difference

## 🎯 Choosing the Right k

The k parameter is crucial and affects:
- **k too small** (k=1) - Noisy, overfitting
- **k too large** - Underfitting, loses local patterns
- **k optimal** - Best generalization

### Finding Optimal k

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

# Try different k values
k_values = range(1, 31)
train_scores = []
test_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    
    # Cross-validation score
    cv_score = cross_val_score(knn, X_train, y_train, cv=5).mean()
    train_scores.append(cv_score)
    
    # Test score
    knn.fit(X_train, y_train)
    test_scores.append(knn.score(X_test, y_test))

# Plot results
plt.figure(figsize=(12, 5))
plt.plot(k_values, train_scores, label='Cross-validation Score')
plt.plot(k_values, test_scores, label='Test Score')
plt.xlabel('k value')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Optimal k Selection')
plt.show()

# Find best k
best_k = k_values[np.argmax(test_scores)]
print(f"Best k: {best_k}")
```

### General Guidelines for k

| Scenario | Suggested k |
|----------|------------|
| Small dataset | 3-5 |
| Balanced, large dataset | √n (√sample size) |
| Imbalanced data | Larger k |
| High noise | Larger k |
| High-dimensional data | Larger k |
| Binary classification | Odd numbers (3, 5, 7) |
| Multi-class (>2 classes) | Any value |

## 📊 Implementation Example

### Basic Classification

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# Load and prepare data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create KNN classifier
knn = KNeighborsClassifier(n_neighbors=5)

# Train model
knn.fit(X_train, y_train)

# Make predictions
y_pred = knn.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# Detailed report
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)
```

### With Probability Predictions

```python
# Get probability estimates
y_proba = knn.predict_proba(X_test)

# Example: probability of each class for first sample
print(f"Sample 1 - Class probabilities: {y_proba[0]}")

# Get the probability of the predicted class
predicted_proba = np.max(y_proba, axis=1)
print(f"Confidence scores: {predicted_proba[:5]}")
```

### Finding k Neighbors

```python
# Find distances and indices of k nearest neighbors
distances, indices = knn.kneighbors(X_test[:5])

print(f"Distances to 5 nearest neighbors:")
print(distances)

print(f"Indices of 5 nearest neighbors:")
print(indices)

# You can inspect which training samples are nearest neighbors
nearest_labels = y_train.iloc[indices[0]]
print(f"Classes of nearest neighbors: {nearest_labels.values}")
```

## 💡 Best Practices

1. **Feature Scaling** - Always scale features before KNN
   ```python
   from sklearn.preprocessing import StandardScaler
   
   scaler = StandardScaler()
   X_train = scaler.fit_transform(X_train)
   X_test = scaler.transform(X_test)
   ```

2. **Choose Appropriate Distance Metric** - Consider your data type and distribution

3. **Optimize k Value** - Use cross-validation to find best k

4. **Handle Imbalanced Data** - Use weights parameter
   ```python
   knn = KNeighborsClassifier(
       n_neighbors=5,
       weights='distance'  # Closer neighbors have more influence
   )
   ```

5. **Use Odd k for Binary Classification** - Avoids ties

6. **Validate on Separate Test Set** - Never use test set to choose k

7. **Consider Feature Selection** - Remove irrelevant features

8. **Use GridSearchCV for Tuning**
   ```python
   from sklearn.model_selection import GridSearchCV
   
   param_grid = {
       'n_neighbors': [3, 5, 7, 9, 11],
       'metric': ['euclidean', 'manhattan'],
       'weights': ['uniform', 'distance']
   }
   
   grid_search = GridSearchCV(
       KNeighborsClassifier(),
       param_grid,
       cv=5
   )
   
   grid_search.fit(X_train, y_train)
   print(f"Best params: {grid_search.best_params_}")
   ```

## 📈 Performance Metrics

### Accuracy
```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
```

### Precision, Recall, F1-Score
```python
from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
```

### Confusion Matrix
```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.show()
```

### ROC-AUC Score
```python
from sklearn.metrics import roc_auc_score

auc_score = roc_auc_score(y_test, y_proba[:, 1])
print(f"ROC-AUC: {auc_score:.4f}")
```

## ⚙️ Advantages and Disadvantages

### Advantages ✓
- **Simple and intuitive** - Easy to understand and explain
- **No training phase** - Predictions are made directly
- **Flexible** - Works for classification and regression
- **Non-parametric** - No assumptions about data distribution
- **Effective** - Often performs well in practice
- **Multi-class support** - Naturally handles multiple classes

### Disadvantages ✗
- **Computationally expensive** - Must calculate distances to all samples
- **Memory intensive** - Stores all training data
- **Sensitive to irrelevant features** - Needs feature selection
- **Sensitive to scale** - Requires feature normalization
- **Slow predictions** - Especially with large datasets
- **Curse of dimensionality** - Performance degrades with many features
- **Imbalanced data issues** - Majority class dominates

## 🚀 Optimization Techniques

### KD-Tree
Efficient nearest neighbor search using tree structure.

```python
knn = KNeighborsClassifier(
    n_neighbors=5,
    algorithm='kd_tree'  # Uses KD-tree algorithm
)
```

### Ball Tree
Better for high-dimensional data.

```python
knn = KNeighborsClassifier(
    n_neighbors=5,
    algorithm='ball_tree'
)
```

### Algorithm Comparison
| Algorithm | Speed | Memory | Best For |
|-----------|-------|--------|----------|
| Brute Force | Slow | Low | Small datasets |
| KD-Tree | Fast | Medium | Low-medium dimensions |
| Ball-Tree | Fast | Medium | High dimensions |

## 🎓 Real-World Application: Digit Recognition

The notebook includes a practical example using the famous digits dataset:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load digit dataset
digits = load_digits()
X, y = digits.data, digits.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Evaluate
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))
```

## 🚨 Common Pitfalls

1. **Not Scaling Features** - Different scales bias distance calculation
2. **Arbitrary k Selection** - Always tune k with cross-validation
3. **Using on High-Dimensional Data** - Curse of dimensionality
4. **Not Removing Irrelevant Features** - Noise affects predictions
5. **Ignoring Class Imbalance** - Majority class bias
6. **Too Small k** - Overfitting to noise
7. **Too Large k** - Underfitting, missing patterns
8. **Not Using Appropriate Metric** - Wrong distance metric for data type

## 📚 Additional Resources

- [scikit-learn KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [Distance Metrics Guide](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.DistanceMetric.html)
- [KNN Theory and Practice](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)
- [Feature Scaling for KNN](https://scikit-learn.org/stable/modules/preprocessing.html)

## 🎯 When to Use KNN

**Perfect For:**
- Small to medium-sized datasets (< 100k samples)
- Non-linear decision boundaries
- Multi-class classification
- Quick prototyping
- When interpretability is important

**Not Suitable For:**
- Large datasets (millions of samples)
- Very high-dimensional data (>100 features)
- Real-time predictions needed
- Imbalanced datasets (without modifications)

## 🤝 Contributing

Contributions welcome! You can:
- Add new distance metrics
- Implement optimization techniques
- Include additional datasets
- Improve visualizations
- Add performance benchmarks

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Musawir456**

GitHub: [@Musawir456](https://github.com/Musawir456)

## 📞 Support

For questions or issues:
1. Check the Jupyter notebooks for examples
2. Review the theory section above
3. Open an issue on GitHub
4. Consult scikit-learn documentation

---

**Last Updated:** 2026  
**Status:** Active Development  
**Best For:** Learning and implementing KNN classification

### Quick Start Code

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load your data
X, y = load_data()

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict and evaluate
y_pred = knn.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
```

Happy Learning! 🎉
