import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

def display_data_types(df):
    st.subheader("Columns and Data Types")
    data_types_df = pd.DataFrame({'Column Name': df.columns, 'Data Type': df.dtypes.values})
    st.write(data_types_df)

def plot_histogram(column):
    fig = px.histogram(x=column, title="Histogram", labels={'x': 'Values', 'y': 'Frequency'})
    st.plotly_chart(fig, use_container_width=True)

def plot_boxplot(column):
    fig = px.box(x=column, title="Box Plot", labels={'x': 'Values'})
    st.plotly_chart(fig, use_container_width=True)

def plot_violinplot(column):
    fig = px.violin(x=column, title="Violin Plot", labels={'x': 'Values'})
    st.plotly_chart(fig, use_container_width=True)

def plot_barplot(column):
    value_counts = column.value_counts()
    fig = px.bar(x=value_counts.index, y=value_counts.values, text=value_counts.values, title="Bar Plot", labels={'x': 'Categories', 'y': 'Count'})
    fig.update_traces(texttemplate='%{text}', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

def plot_pie_chart(column):
    fig = px.pie(names=column.value_counts().index, values=column.value_counts().values, title="Pie Chart")
    st.plotly_chart(fig, use_container_width=True)

def plot_count_plot(column):
    fig = px.bar(y=column.value_counts().index, x=column.value_counts().values, orientation='h', title="Count Plot", labels={'x': 'Count', 'y': 'Categories'})
    st.plotly_chart(fig, use_container_width=True)

def plot_word_cloud(column):
    st.subheader("Word Cloud:")
    # Convert non-string data to string
    column = column.apply(lambda x: str(x))
    # Generate word cloud from column values
    wordcloud = WordCloud(width=800, height=400, background_color ='white').generate(' '.join(column))
    fig = go.Figure(go.Image(z=wordcloud))
    fig.update_layout(title="Word Cloud", xaxis={'visible': False}, yaxis={'visible': False})
    st.plotly_chart(fig, use_container_width=True)

def numerical_analysis(column):
    st.subheader("Statistical Measures:")
    st.subheader("Measures of Central Tendency:")
    st.write(f"Mean: {column.mean()}")
    st.write(f"Median: {column.median()}")
    st.write(f"Mode: {column.mode()[0]}")
    st.subheader("Measures of Dispersion:")
    st.write(f"Range: {column.min()} - {column.max()}")
    st.write(f"Variance: {round(column.var(), 2)}")
    st.write(f"Standard Deviation: {round(column.std(), 2)}")
    st.subheader("Measures of Shape:")
    st.write(f"Skewness: {round(column.skew(), 2)}")
    st.write(f"Kurtosis: {round(column.kurtosis(), 2)}")
    st.subheader("Quartiles and Interquartile Range (IQR):")
    quartiles = column.quantile([0.25, 0.50, 0.75]).to_frame().T
    st.dataframe(quartiles)
    st.write(f"IQR: {column.quantile(0.75) - column.quantile(0.25)}")
    st.subheader("Percentiles:")
    percentiles = column.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_frame().T
    st.dataframe(percentiles)
    st.subheader("Graphs:")
    plot_histogram(column)
    plot_boxplot(column)
    plot_violinplot(column)
    
def categorical_analysis(column):
    st.write(f"Number of Unique Values: {column.nunique()}")
    st.write("Value Counts:")
    st.write(column.value_counts())
    st.subheader("Graphs:")
    plot_word_cloud(column)
    plot_barplot(column)
    plot_pie_chart(column)
    plot_count_plot(column)

def datetime_analysis(column):
    st.write(f"Minimum Date: {column.min()}")
    st.write(f"Maximum Date: {column.max()}")
    st.write(f"Mean: {column.mean()}")
    st.write(f"Median: {column.median()}")
    st.write(f"Mode: {column.mode()[0]}")
    st.write(f"Range: {column.max() - column.min()}")
    st.write(f"Standard Deviation: {column.std()}")
    st.write(f"25th Percentile (Q1): {column.quantile(0.25)}")
    st.write(f"50th Percentile (Median): {column.quantile(0.50)}")
    st.write(f"75th Percentile (Q3): {column.quantile(0.75)}")
    st.write(f"IQR (Interquartile Range): {column.quantile(0.75) - column.quantile(0.25)}")
    numerical_column = column.map(lambda x: x.value)
    st.write(f"Skewness: {numerical_column.skew()}")
    st.write(f"Kurtosis: {numerical_column.kurtosis()}")
    st.subheader("Graphs:")
    st.subheader("Histograms:")
    plot_histogram(column)
    st.subheader("Box Plot:")
    plot_boxplot(column)

def bool_analysis(column):
    count_true = column.sum()
    count_false = len(column) - count_true
    percentage_true =round(count_true / len(column) * 100, 2)
    percentage_false = round(100 - percentage_true, 2)
    mode_value = column.mode().values[0]
    mean_value = column.mean()
    median_value = column.median()
    st.write("Statistics:")
    st.write(f"Count of True: {count_true}")
    st.write(f"Count of False: {count_false}")
    st.write(f"Percentage of True: {percentage_true}")
    st.write(f"Percentage of False: {percentage_false}")
    st.write(f"Mode: {mode_value}")
    st.write(f"Mean: {mean_value}")
    st.write(f"Median: {median_value}")
    st.write("Graphical Representations:")
    plot_barplot(column)
    plot_pie_chart(column)
    plot_histogram(column)
    plot_boxplot(column)
    plot_violinplot(column)

def timedelta_analysis(column):
    st.write(f"Minimum Time Delta: {column.min()}")
    st.write(f"Maximum Time Delta: {column.max()}")

def complex_analysis(column):
    st.write("Complex numbers analysis is not yet implemented.")

