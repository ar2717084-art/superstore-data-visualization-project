import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import squarify

# -----------------------------
# Visualization Settings
# -----------------------------

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10,6)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv('../dataset/Sample - Superstore.csv', encoding='latin1')

print(df.head())

# -----------------------------
# Dataset Overview
# -----------------------------

print("Rows and Columns:", df.shape)

print("\nColumns:\n", df.columns)

print("\nData Types:\n", df.dtypes)

# -----------------------------
# Data Cleaning
# -----------------------------

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])

# -----------------------------
# Summary Statistics
# -----------------------------

print(df.describe())

print("Mean Sales:", df['Sales'].mean())

print("Median Sales:", df['Sales'].median())

print("Mode Sales:", df['Sales'].mode()[0])

print("Standard Deviation:", df['Sales'].std())

# -----------------------------
# Correlation Analysis
# -----------------------------

correlation = df[['Sales','Profit','Quantity','Discount']].corr()

print(correlation)

# -----------------------------
# Heatmap
# -----------------------------

plt.figure(figsize=(8,6))

sns.heatmap(correlation, annot=True, cmap='coolwarm')

plt.title('Correlation Heatmap')

plt.savefig('../screenshots/heatmap.png')

plt.show()

# -----------------------------
# Pair Plot
# -----------------------------

sns.pairplot(df[['Sales','Profit','Quantity','Discount']])

plt.savefig('../screenshots/pairplot.png')

plt.show()

# -----------------------------
# Bar Chart
# -----------------------------

category_sales = df.groupby('Category')['Sales'].sum().reset_index()

sns.barplot(x='Category', y='Sales', data=category_sales)

plt.title('Sales by Category')

plt.savefig('../screenshots/bar_chart.png')

plt.show()

# -----------------------------
# Pie Chart
# -----------------------------

segment_sales = df.groupby('Segment')['Sales'].sum()

plt.pie(segment_sales,
        labels=segment_sales.index,
        autopct='%1.1f%%')

plt.title('Sales Distribution by Segment')

plt.savefig('../screenshots/pie_chart.png')

plt.show()

# -----------------------------
# Histogram
# -----------------------------

plt.hist(df['Sales'], bins=30)

plt.title('Sales Distribution')

plt.xlabel('Sales')

plt.ylabel('Frequency')

plt.savefig('../screenshots/histogram.png')

plt.show()

# -----------------------------
# Box Plot
# -----------------------------

sns.boxplot(x=df['Profit'])

plt.title('Profit Boxplot')

plt.savefig('../screenshots/boxplot.png')

plt.show()

# -----------------------------
# Scatter Plot
# -----------------------------

sns.scatterplot(x='Sales',
                y='Profit',
                data=df)

plt.title('Sales vs Profit')

plt.savefig('../screenshots/scatter_plot.png')

plt.show()

# -----------------------------
# Violin Plot
# -----------------------------

sns.violinplot(x='Category',
               y='Profit',
               data=df)

plt.title('Profit Distribution by Category')

plt.savefig('../screenshots/violin_plot.png')

plt.show()

# -----------------------------
# Time Series Analysis
# -----------------------------

df['Month'] = df['Order Date'].dt.to_period('M')

monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()

monthly_sales['Month'] = monthly_sales['Month'].astype(str)

# -----------------------------
# Line Graph
# -----------------------------

plt.figure(figsize=(14,6))

plt.plot(monthly_sales['Month'],
         monthly_sales['Sales'])

plt.xticks(rotation=90)

plt.title('Monthly Sales Trend')

plt.savefig('../screenshots/line_chart.png')

plt.show()

# -----------------------------
# Moving Average
# -----------------------------

monthly_sales['Moving Average'] = monthly_sales['Sales'].rolling(window=3).mean()

plt.figure(figsize=(14,6))

plt.plot(monthly_sales['Month'],
         monthly_sales['Sales'],
         label='Sales')

plt.plot(monthly_sales['Month'],
         monthly_sales['Moving Average'],
         label='Moving Average')

plt.xticks(rotation=90)

plt.legend()

plt.title('Moving Average Trend')

plt.savefig('../screenshots/moving_average.png')

plt.show()

# -----------------------------
# Treemap
# -----------------------------

category_profit = df.groupby('Category')['Profit'].sum().reset_index()

squarify.plot(
    sizes=category_profit['Profit'],
    label=category_profit['Category'],
    alpha=0.8
)

plt.title('Profit Treemap by Category')

plt.axis('off')

plt.savefig('../screenshots/treemap.png')

plt.show()

# -----------------------------
# Bubble Chart
# -----------------------------

plt.figure(figsize=(10,6))

plt.scatter(
    df['Sales'],
    df['Profit'],
    s=df['Quantity']*20,
    alpha=0.5
)

plt.xlabel('Sales')

plt.ylabel('Profit')

plt.title('Bubble Chart: Sales vs Profit')

plt.savefig('../screenshots/bubble_chart.png')

plt.show()

# -----------------------------
# Interactive Dashboard
# -----------------------------

fig = px.scatter(
    df,
    x='Sales',
    y='Profit',
    color='Category',
    size='Quantity',
    hover_data=['Region']
)

fig.show()

print("\nProject Completed Successfully")
