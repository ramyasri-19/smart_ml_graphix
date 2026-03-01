import streamlit as st
import pandas as pd
import numpy as np
import os
import base64
import tempfile
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.stats.diagnostic as smd
from matplotlib.backends.backend_pdf import PdfPages
from wordcloud import WordCloud
import sweetviz as sv



def preprocess_missing_values(df, attr, preprocessing_option):
    if preprocessing_option == "Mean":
        df[attr].fillna(df[attr].mean(), inplace=True)
    elif preprocessing_option == "Median":
        df[attr].fillna(df[attr].median(), inplace=True)
    elif preprocessing_option == "Regression":
        # Create a pipeline with imputer and linear regression
        imputer = SimpleImputer(strategy='mean')
        model = LinearRegression()
        pipeline = Pipeline(steps=[('imputer', imputer), ('model', model)])
        # Split the data into predictors (X) and the target variable (y)
        missing_data = df[df[attr].isnull()]
        if not missing_data.empty:
            X = df.drop([attr], axis=1)
            y = df[attr]
            # Remove rows with missing target values
            X = X[~y.isnull()]
            y = y.dropna()
            # Fit the model
            pipeline.fit(X, y)
            # Predict missing values
            imputed_values = pipeline.predict(missing_data.drop([attr], axis=1))
            df.loc[df[attr].isnull(), attr] = imputed_values
    elif preprocessing_option == "K-Nearest Neighbors":
        imputer = KNNImputer(n_neighbors=5, weights="uniform")
        df[attr] = imputer.fit_transform(df[[attr]])
    elif preprocessing_option == "Forward-Fill":
        df[attr].fillna(method='ffill', inplace=True)
    elif preprocessing_option == "Backward-Fill":
        df[attr].fillna(method='bfill', inplace=True)
    elif preprocessing_option == "Interpolation":
        df[attr] = df[attr].interpolate(method='linear', axis=0, limit_direction='both')
    elif preprocessing_option == "Mode":
        mode_value = df[attr].mode()[0]
        df[attr].fillna(mode_value, inplace=True)
    elif preprocessing_option == "Remove Column":
        df.drop(columns=[attr], inplace=True)
    elif preprocessing_option == "Remove Row":
        df.dropna(subset=[attr], inplace=True)
    elif preprocessing_option == "Interpolation":
            df[attr] = df[attr].interpolate()
    elif preprocessing_option == "Random":
        if df[attr].dtype == "bool":
            df[attr].fillna(np.random.choice([True, False]), inplace=True)
        elif df[attr].dtype == "object":
            unique_values = df[attr].unique()
            df[attr].fillna(np.random.choice(unique_values), inplace=True)
        elif np.issubdtype(df[attr].dtype, np.number):
            # Generate random values within the range of the column's min and max
            min_val = df[attr].min()
            max_val = df[attr].max()
            df[attr].fillna(np.random.uniform(min_val, max_val), inplace=True)

# Function to transform date column into numeric using various techniques
def transform_date_column(df, date_column, transformation_option):
    if transformation_option == "Timestamp":
        df[date_column] = pd.to_datetime(df[date_column])
        df[date_column] = df[date_column].apply(lambda x: x.timestamp()).astype(int)  # Convert to Unix timestamp
    elif transformation_option == "Year":
        df[date_column] = df[date_column].dt.year
    elif transformation_option == "Month":
        df[date_column] = df[date_column].dt.month
    elif transformation_option == "Day":
        df[date_column] = df[date_column].dt.day
    elif transformation_option == "Elapsed Time":
        df[date_column] = (df[date_column] - df[date_column].min()).dt.total_seconds()
    elif transformation_option == "Day of the Week":
        df[date_column] = df[date_column].dt.dayofweek
    elif transformation_option == "Day of the Year":
        df[date_column] = df[date_column].dt.dayofyear
    elif transformation_option == "Quarter":
        df[date_column] = df[date_column].dt.quarter

def convert_data_types(df, column, data_type):
    try:
        df[column] = df[column].astype(data_type)
    except ValueError:
        st.error(f"Failed to convert {column} to {data_type} data type.")

def remove_duplicates(df, remove_duplicates_by_row, remove_duplicates_by_column):
    if remove_duplicates_by_row:
        df.drop_duplicates(inplace=True)
    if remove_duplicates_by_column:
        df = df.T.drop_duplicates().T
    return df

def numerical_analysis(column):
    st.subheader("Statistical Measures:")
    st.subheader("Measures of Central Tendency:")
    st.write(f"Mean: {column.mean()}")
    st.write(f"Median: {column.median()}")
    st.write(f"Mode: {column.mode()[0]}")
    st.subheader("Measures of Dispersion:")
    st.write(f"Range: {column.max() - column.min()}")
    st.write(f"Variance: {column.var()}")
    st.write(f"Standard Deviation: {column.std()}")
    st.subheader("Measures of Shape:")
    st.write(f"Skewness: {column.skew()}")
    st.write(f"Kurtosis: {column.kurtosis()}")
    st.subheader("Quartiles and Interquartile Range (IQR):")
    quartiles = column.quantile([0.25, 0.50, 0.75]).to_frame().T
    st.dataframe(quartiles)
    st.write(f"IQR: {column.quantile(0.75) - column.quantile(0.25)}")
    st.subheader("Percentiles:")
    percentiles = column.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_frame().T
    st.dataframe(percentiles)
    
    st.subheader("Tests:")
    st.write("Shapiro-Wilk Test - Normality:", stats.shapiro(column))
    st.write("Kolmogorov-Smirnov Test - Normality:", stats.kstest(column, 'norm'))
    st.write("Jarque-Bera Test - Normality:", stats.jarque_bera(column))
    # Anderson-Darling Test for Normality
    ad_statistic, ad_critical_values, ad_significance_levels = stats.anderson(column)
    st.write("Anderson-Darling Test - Normality:")
    st.write(f"Statistic: {ad_statistic}")
    st.write(f"Critical Values: {ad_critical_values}")
    st.write(f"Significance Levels: {ad_significance_levels}")
    st.write("Levene's Test:", stats.levene(column, column.sample(30)))
    st.write("F-test - Variances:", stats.f_oneway(column.sample(30), column.sample(30)))
    st.write("Chi-Squared Test - Goodness of Fit:", stats.chisquare(column))
    st.write("Kruskal-Wallis Test:", stats.kruskal(column.sample(30), column.sample(30), column.sample(30)))
    st.write("Wilcoxon Signed-Rank Test:", stats.wilcoxon(column.sample(30), column.sample(30)))

    st.subheader("Outlier Detection Tests:")
    z_scores = np.abs(stats.zscore(column))
    st.write("Z-score Test - Outliers:", len(np.where(z_scores > 3)[0]))


    st.subheader("Graphs:")
    plot_histogram(column)
    plot_boxplot(column)
    plot_pdf(column)
    plot_cdf(column)
    plot_qqplot(column)
    plot_violinplot(column)
    plot_ecdf(column)
    plot_rugplot(column)

def plot_histogram(column):
    st.subheader("Histogram:")
    fig, ax = plt.subplots()
    ax.hist(column, bins='auto')
    ax.set_xlabel("Values")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

def plot_boxplot(column):
    st.subheader("Box Plot:")
    fig, ax = plt.subplots()
    sns.boxplot(x=column, ax=ax)
    st.pyplot(fig)

def plot_pdf(column):
    st.subheader("Probability Density Function (PDF) Plot:")
    fig, ax = plt.subplots()
    sns.kdeplot(column, shade=True, ax=ax)
    ax.set_xlabel("Values")
    ax.set_ylabel("Density")
    st.pyplot(fig)

def plot_cdf(column):
    st.subheader("Cumulative Density Function (CDF) Plot:")
    fig, ax = plt.subplots()
    sns.kdeplot(column, cumulative=True, ax=ax)
    ax.set_xlabel("Values")
    ax.set_ylabel("Cumulative Probability")
    st.pyplot(fig)

def plot_qqplot(column):
    st.subheader("QQ Plot (Quantile-Quantile Plot):")
    fig, ax = plt.subplots()
    stats.probplot(column, dist="norm", plot=ax)
    st.pyplot(fig)

def plot_violinplot(column):
    st.subheader("Violin Plot:")
    fig, ax = plt.subplots()
    sns.violinplot(x=column, ax=ax)
    st.pyplot(fig)

def plot_ecdf(column):
    st.subheader("Empirical Cumulative Distribution Function (ECDF) Plot:")
    fig, ax = plt.subplots()
    x = np.sort(column)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.plot(x, y, marker='.', linestyle='none')
    ax.set_xlabel("Values")
    ax.set_ylabel("Cumulative Probability")
    st.pyplot(fig)

def plot_rugplot(column):
    st.subheader("Rug Plot:")
    fig, ax = plt.subplots()
    sns.rugplot(column, height=0.1, ax=ax)
    ax.set_xlabel("Values")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)


def categorical_analysis(column):
    st.write(f"Number of Unique Values: {column.nunique()}")
    st.write("Value Counts:")
    st.write(column.value_counts())

    st.subheader("Graphs:")
    plot_word_cloud(column)
    plot_barplot(column)
    plot_pie_chart(column)
    plot_count_plot(column)
    

def plot_barplot(column):
    st.subheader("Bar Plot:")
    fig, ax = plt.subplots()
    sns.countplot(x=column, ax=ax)
    ax.set_xlabel("Categories")
    ax.set_ylabel("Count")
    st.pyplot(fig)

def plot_pie_chart(column):
    st.subheader("Pie Chart:")
    fig, ax = plt.subplots()
    column.value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)

def plot_count_plot(column):
    st.subheader("Count Plot:")
    fig, ax = plt.subplots()
    sns.countplot(y=column, ax=ax)
    ax.set_xlabel("Count")
    ax.set_ylabel("Categories")
    st.pyplot(fig)

def plot_word_cloud(column):
    st.subheader("Word Cloud:")
    # Generate word cloud from column values
    wordcloud = WordCloud(width=800, height=400, background_color ='white').generate(' '.join(column))
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud')
    st.pyplot(plt)

def datetime_analysis(column):
    st.write(f"Minimum Date: {column.min()}")
    st.write(f"Maximum Date: {column.max()}")

def timedelta_analysis(column):
    st.write(f"Minimum Time Delta: {column.min()}")
    st.write(f"Maximum Time Delta: {column.max()}")

def complex_analysis(column):
    st.write("Complex numbers analysis is not yet implemented.")

def bool_analysis(column):
    st.write("Boolean analysis is not yet implemented.")

def category_analysis(column):
    st.write(f"Number of Unique Categories: {column.nunique()}")
    st.write("Category Counts:")
    st.write(column.value_counts())

def bytes_analysis(column):
    st.write("Bytes analysis is not yet implemented.")

def bytearray_analysis(column):
    st.write("ByteArray analysis is not yet implemented.")

def none_analysis(column):
    st.write("None analysis is not yet implemented.")



def generate_sweetviz_report(df, filename="Sweetviz_Report"):
    # Generate the Sweetviz report
    report = sv.analyze(df)

    # Save the report to a temporary HTML file
    temp_file_path = os.path.join(tempfile.gettempdir(), f"{filename}_sweetviz_report.html")
    report.show_html(temp_file_path, open_browser=False)

    # Read the contents of the temporary HTML file
    with open(temp_file_path, "rb") as f:
        report_content = f.read()

    # Remove the temporary HTML file
    os.remove(temp_file_path)

    # Return the report content
    return report_content


# Function to create a download link
def get_download_link(content, filename):
    b64 = base64.b64encode(content).decode()
    href = f'<a href="data:file/html;base64,{b64}" download="{filename}">Download {filename}</a>'
    return href
