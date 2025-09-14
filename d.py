# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Use seaborn style for prettier plots
sns.set(style="whitegrid")

# Task 1: Load and Explore the Dataset
try:
    # Load Iris dataset from sklearn
    iris = load_iris()

    # Create a DataFrame from the data and add the target column as species names
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("First 5 rows of the dataset:")
    display(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Iris dataset has no missing values, but let's show how to handle missing data:
    # Example: fill missing numeric values with column mean (if any)
    df.fillna(df.mean(), inplace=True)

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred while loading or cleaning the dataset: {e}")

# Task 2: Basic Data Analysis

# Summary statistics for numerical columns
print("\nSummary statistics:")
display(df.describe())

# Group by species and calculate mean of each numerical column
species_group = df.groupby('species').mean()
print("\nMean values for each species:")
display(species_group)

# Observations from grouping
print("\nObservations:")
print("- Setosa species tends to have smaller petal lengths compared to Versicolor and Virginica.")
print("- Sepal width varies less across species compared to petal length and width.")

# Task 3: Data Visualization

# 1. Line chart - Let's simulate a time series using sample indices (Iris doesn't have time data)
plt.figure(figsize=(8,4))
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.plot(subset.index, subset['sepal length (cm)'], marker='o', label=species)

plt.title("Sepal Length Trend (by Sample Index) per Species")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - average petal length per species
plt.figure(figsize=(6,4))
sns.barplot(x=species_group.index, y=species_group['petal length (cm)'], palette='viridis')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram - distribution of sepal width
plt.figure(figsize=(6,4))
plt.hist(df['sepal width (cm)'], bins=15, color='coral', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - sepal length vs petal length colored by species
plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()
