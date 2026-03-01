import streamlit as st
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, MinMaxScaler, LabelEncoder, OrdinalEncoder, RobustScaler, MaxAbsScaler, QuantileTransformer, PowerTransformer, Normalizer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
import category_encoders as ce
from scipy.stats.mstats import winsorize
from scipy.stats import boxcox, chi2, trim_mean, yeojohnson, zscore
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import IsolationForest
from sklearn.metrics import make_scorer, average_precision_score, f1_score, precision_score, recall_score, accuracy_score, matthews_corrcoef, confusion_matrix, precision_recall_curve, roc_curve
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, matthews_corrcoef,
                             confusion_matrix, precision_recall_curve, roc_curve)
import plotly.figure_factory as ff
import plotly.express as px
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, average_precision_score

def convert_data_types(df, column, data_type):
    try:
        df[column] = df[column].astype(data_type)
    except ValueError:
        st.error(f"Failed to convert {column} to {data_type} data type.")
    return df

def remove_duplicates(df, remove_duplicates_by_row, remove_duplicates_by_column):
    if remove_duplicates_by_row:
        df.drop_duplicates(inplace=True)
    if remove_duplicates_by_column:
        df = df.T.drop_duplicates().T
    return df

# Function to preprocess missing values based on data type and selected method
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
    elif preprocessing_option == "None":
        pass  # No preprocessing needed for this attribute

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

# Function to encode categorical variables based on selected technique
def encode_categorical(df, encoding_option):
    if encoding_option == "One-Hot Encoding":
        df_encoded = pd.get_dummies(df, drop_first=True)
    elif encoding_option == "Label Encoding":
        le = LabelEncoder()
        df_encoded = df.apply(lambda col: le.fit_transform(col) if col.dtype == 'object' else col)
    elif encoding_option == "Ordinal Encoding":
        ordinal_encoder = ce.OrdinalEncoder()
        df_encoded = ordinal_encoder.fit_transform(df)
    elif encoding_option == "Binary Encoding":
        binary_encoder = ce.BinaryEncoder()
        df_encoded = binary_encoder.fit_transform(df)
    elif encoding_option == "Count Encoding":
        count_encoder = ce.CountEncoder()
        df_encoded = count_encoder.fit_transform(df)
    elif encoding_option == "Frequency Encoding":
        frequency_encoder = ce.CountEncoder(normalize=True)
        df_encoded = frequency_encoder.fit_transform(df)
    
    return df_encoded


# Function to Feature Scale variables based on selected technique
def feature_scaling(df, scaling_option):
    if scaling_option != "None":
        # Exclude datetime columns from scaling
        datetime_columns = df.select_dtypes(include=['datetime64']).columns
        columns_to_scale = [col for col in df.columns if col not in datetime_columns]
        if scaling_option == "Min-Max Scaling":
            scaler = MinMaxScaler()
            df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
        elif scaling_option == "Standardization":
            scaler = StandardScaler()
            df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
        elif scaling_option == "Robust Scaling":
            robust_scaler = RobustScaler()
            df[columns_to_scale] = robust_scaler.fit_transform(df[columns_to_scale])
        elif scaling_option == "Max Absolute Scaling":
            maxabs_scaler = MaxAbsScaler()
            df[columns_to_scale] = maxabs_scaler.fit_transform(df[columns_to_scale])
        elif scaling_option == "Log Transformation":
            df[columns_to_scale] = np.log1p(df[columns_to_scale])
        elif scaling_option == "Box-Cox Transformation":
            for col in columns_to_scale:
                df[col] = boxcox(df[col] + 1)[0]
        elif scaling_option == "Yeo-Johnson Transformation":
            for col in columns_to_scale:
                df[col] = yeojohnson(df[col])[0]
        elif scaling_option == "Quantile Transformation":
            quantile_transformer = QuantileTransformer(output_distribution='normal')
            df[columns_to_scale] = quantile_transformer.fit_transform(df[columns_to_scale])
        elif scaling_option == "Power Transformation":
            power_transformer = PowerTransformer(method='yeo-johnson')
            df[columns_to_scale] = power_transformer.fit_transform(df[columns_to_scale])
        elif scaling_option == "Unit Vector Scaling":
            normalizer = Normalizer()
            df[columns_to_scale] = normalizer.fit_transform(df[columns_to_scale])
        elif scaling_option == "Max-Min Clipping":
            min_clip_threshold = 0.0  # Set your minimum threshold here
            max_clip_threshold = 1.0  # Set your maximum threshold here
            for col in columns_to_scale:
                df[col] = np.clip(df[col], min_clip_threshold, max_clip_threshold)
        elif scaling_option == "Quantization":
            num_bins = 10  # Set the number of bins here
            for col in columns_to_scale:
                df[col] = np.round(df[col] * num_bins) / num_bins
        elif scaling_option == "Winsorization":
            winsor_lower = 0.05  # Set the lower percentile here
            winsor_upper = 0.95  # Set the upper percentile here
            for col in columns_to_scale:
                df[col] = winsorize(df[col], limits=(winsor_lower, winsor_upper))
        elif scaling_option == "Normalization by Sum":
            target_sum = 1.0  # Set the target sum here
            for col in columns_to_scale:
                df[col] = df[col] / df[col].sum() * target_sum
        elif scaling_option == "Rank Scaling":
            for col in columns_to_scale:
                df[col] = df[col].rank()

    return df

def anomaly_detection(df, selected_attributes, test_size, algorithm):
    train_df = df[selected_attributes].sample(frac=(100 - test_size) / 100, random_state=42)
    test_df = df[selected_attributes].drop(train_df.index)
    if train_df.empty or not train_df.columns.any():
        raise ValueError("At least one valid column is required in the DataFrame.")
    if algorithm == "Isolation Forest":
        model = IsolationForest(contamination=0.1, random_state=42)
    elif algorithm == "One-Class SVM":
        model = OneClassSVM(nu=0.1)
    elif algorithm == "Elliptic Envelope":
        model = EllipticEnvelope(contamination=0.1)
    else:
        raise ValueError("Invalid algorithm specified.")
        
    model.fit(train_df)
    y_pred = model.predict(test_df)
    num_anomalies = np.sum(y_pred == -1)

    # Evaluate the model
    f1 = f1_score([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    y_scores = model.decision_function(test_df)
    roc_auc = roc_auc_score([1] * (len(test_df) - num_anomalies) + [-1] * num_anomalies, y_scores)
    precision = precision_score([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(test_df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    # Threshold Selection
    fpr, tpr, thresholds = roc_curve([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_scores)
    optimal_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[optimal_idx]

    # Visualization
    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(test_df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_fig = px.histogram(
        x=y_pred,
        title='Anomaly Score Distribution',
        labels={'x': 'Anomaly Score'}
    )

    feature_dist_fig = px.histogram(
        df,
        x=selected_attributes,
        title='Feature Distribution',
        labels={'x': 'Feature'},
    )
    feature_dist_fig.update_layout(barmode='group', xaxis_title='Feature', yaxis_title='Count', title='Feature Distribution with Anomaly Scores')
    # Scatterplot for Anomaly Scores
    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_scores)),
        y=y_scores,
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Anomaly Score')
    )

    # Display evaluation results
    # Assuming st.write() returns a dictionary named evaluation_results
    evaluation_results = {
        "Algorithm": algorithm,
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(test_df),
        "F1-Score": f1,
        "Optimal Threshold": best_threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

# Display the DataFrame
    st.subheader(f"{algorithm} Evaluation Metrics")
    st.write(df_evaluation_results)
        # Display the plots
    # Display the scatterplot
    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_fig)
    st.plotly_chart(feature_dist_fig)
    # Save outliers to CSV and provide download button
    outliers_df = test_df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV
    st.subheader("Download Anomalies")
    st.download_button(
    label="Download Outliers as CSV",
    data=outliers_csv,
    file_name='outliers.csv',
    mime='text/csv',
    key=f"download_outliers_{algorithm}"
    )

def anomaly_detection_lof(df, selected_attributes, algorithm):
    model = LocalOutlierFactor(contamination=0.1)
    y_pred = model.fit_predict(df[selected_attributes])  # Assuming selected_attributes are used for prediction
    num_anomalies = np.sum(y_pred == -1)

    # Evaluate the model
    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    # Visualization
    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-model.negative_outlier_factor_,  # Use negative LOF scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Local Outlier Factor Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": algorithm,
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])
    # Calculate feature importance
    feature_importance = pd.DataFrame(model.negative_outlier_factor_, columns=["LOF Score"], index=df.index)
    feature_importance = feature_importance.abs().mean().sort_values(ascending=False)

    feature_importance_fig = px.bar(
        x=feature_importance.index,
        y=feature_importance.values,
        labels={'x': 'Feature', 'y': 'Mean LOF Score'},
        title='Feature Importance'
    )
    anomaly_score_fig = px.histogram(
        x=y_pred,
        title='Anomaly Score Distribution',
        labels={'x': 'Anomaly Score'}
    )

    # Display the DataFrame
    st.subheader(f"{algorithm} Evaluation Metrics")
    st.write(df_evaluation_results)
        # Display the plots
    # Display the scatterplot   
    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_fig)
    st.plotly_chart(feature_importance_fig)
    # Save outliers to CSV and provide download button
    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV
    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key=f"download_outliers_{algorithm}"
    ) 
  
def anomaly_detection_kmeans(df, selected_attributes, algorithm):
    model = KMeans(n_clusters=2, random_state=42)
    y_pred = model.fit_predict(df[selected_attributes])
    
    # Determine which cluster represents anomalies
    anomalies_cluster = np.argmax(np.bincount(y_pred))

    # Generate labels where anomalies are labeled as 1 and normal data as 0
    labels = np.where(y_pred == anomalies_cluster, 1, 0)
    
    # Compute the number of anomalies
    num_anomalies = np.sum(labels)

    # Evaluate the model
    f1 = f1_score([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    precision = precision_score([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    recall = recall_score([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    accuracy = accuracy_score([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    pr_auc = average_precision_score([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    mcc = matthews_corrcoef([1] * num_anomalies + [0] * (len(df) - num_anomalies), labels)
    tn, fp, fn, tp = confusion_matrix([0] * (len(df) - num_anomalies) + [1] * num_anomalies, labels).ravel()

    # Visualization
    cm = confusion_matrix([0] * (len(df) - num_anomalies) + [1] * num_anomalies, labels)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([0] * (len(df) - num_anomalies) + [1] * num_anomalies, labels)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([0] * (len(df) - num_anomalies) + [1] * num_anomalies, labels)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=(y_pred == anomalies_cluster).astype(int),  # Anomaly points are marked as 1
        mode='markers',
        marker=dict(
            color=np.where(y_pred == anomalies_cluster, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index'),
        yaxis=dict(title='Anomaly Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": "K-means",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    # Display the DataFrame
    st.subheader("K-means Evaluation Metrics")
    st.write(df_evaluation_results)

    # Display the plots
    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    # Save anomalies to CSV and provide download button
    anomalies_df = df[labels == 1]  # Extract anomalies
    anomalies_csv = anomalies_df.to_csv(index=False)  # Convert anomalies to CSV
    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Anomalies as CSV",
        data=anomalies_csv,
        file_name='anomalies.csv',
        mime='text/csv',
        key="download_anomalies_kmeans"
    )   

def anomaly_detection_isolation_forest(df, selected_attributes, test_size):
    parameters = {'n_estimators': [100, 200, 300], 'max_samples': [100, 200, 300], 'contamination': [0.01, 0.05, 0.1]}
    
    # Define a custom scorer
    custom_scorer = make_scorer(average_precision_score, needs_threshold=True)
    
    clf = GridSearchCV(IsolationForest(), parameters, cv=5, scoring=custom_scorer)
    clf.fit(df[selected_attributes])

    y_pred = clf.predict(df[selected_attributes])

    num_anomalies = sum(y_pred == -1)

    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-clf.best_estimator_.decision_function(df[selected_attributes]),  # Use negative outlier scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Outlier Score')
    )

    evaluation_results = {
        "Algorithm": "Isolation Forest",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    feature_importance = pd.DataFrame(clf.best_estimator_.decision_function(df[selected_attributes]), columns=["Outlier Score"], index=df.index)
    feature_importance = feature_importance.abs().mean().sort_values(ascending=False)

    feature_importance_fig = px.bar(
        x=feature_importance.index,
        y=feature_importance.values,
        labels={'x': 'Feature', 'y': 'Mean Outlier Score'},
        title='Feature Importance'
    )

    anomaly_score_fig = px.histogram(
        x=clf.best_estimator_.decision_function(df[selected_attributes]),
        title='Anomaly Score Distribution',
        labels={'x': 'Anomaly Score'}
    )

    st.subheader("Isolation Forest- Grid Search CV Evaluation Metrics")
    st.write(df_evaluation_results)

    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_fig)
    st.plotly_chart(feature_importance_fig)

    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key=f"download_outliers_Isolation_Forest"
    )
def anomaly_detection_isolation_forest_random(df, selected_attributes, test_size):
    parameters = {'n_estimators': [100, 200, 300], 'max_samples': [100, 200, 300], 'contamination': [0.01, 0.05, 0.1]}
    
    # Define a custom scorer
    custom_scorer = make_scorer(average_precision_score, needs_threshold=True)
    
    clf = RandomizedSearchCV(IsolationForest(), parameters, cv=5, scoring=custom_scorer, n_iter=10)  # Adjust n_iter as needed
    clf.fit(df[selected_attributes])

    y_pred = clf.predict(df[selected_attributes])

    num_anomalies = sum(y_pred == -1)

    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-clf.best_estimator_.decision_function(df[selected_attributes]),  # Use negative outlier scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Outlier Score')
    )

    evaluation_results = {
        "Algorithm": "Isolation Forest",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    feature_importance = pd.DataFrame(clf.best_estimator_.decision_function(df[selected_attributes]), columns=["Outlier Score"], index=df.index)
    feature_importance = feature_importance.abs().mean().sort_values(ascending=False)

    feature_importance_fig = px.bar(
        x=feature_importance.index,
        y=feature_importance.values,
        labels={'x': 'Feature', 'y': 'Mean Outlier Score'},
        title='Feature Importance'
    )

    anomaly_score_fig = px.histogram(
        x=clf.best_estimator_.decision_function(df[selected_attributes]),
        title='Anomaly Score Distribution',
        labels={'x': 'Anomaly Score'}
    )

    st.subheader("Isolation Forest- Random Search CV Evaluation Metrics")
    st.write(df_evaluation_results)

    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_fig)
    st.plotly_chart(feature_importance_fig)

    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key=f"download_outliers_Isolation_Forest"
    )
from sklearn.metrics import make_scorer, average_precision_score
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, average_precision_score, matthews_corrcoef, confusion_matrix, precision_recall_curve, roc_curve

def anomaly_detection_one_class_svm(df, selected_attributes, test_size):
    parameters = {'kernel': ['linear', 'rbf', 'poly'], 'gamma': ['auto', 'scale']}
    custom_scorer = make_scorer(average_precision_score)
    clf = GridSearchCV(OneClassSVM(), parameters, cv=5, scoring=custom_scorer)
    clf.fit(df[selected_attributes])

    y_pred = clf.predict(df[selected_attributes])

    num_anomalies = sum(y_pred == -1)

    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-clf.best_estimator_.decision_function(df[selected_attributes]),  # Use decision function scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Outlier Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": "One-Class SVM",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    # Display the DataFrame
    st.subheader("One-Class SVM Evaluation Metrics")
    st.write(df_evaluation_results)

    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_scatter_fig)

    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key=f"download_outliers_OneClassSVM"
    )
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, average_precision_score, matthews_corrcoef, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.model_selection import GridSearchCV
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
import streamlit as st
def anomaly_detection_grid_lof(df, selected_attributes):
    parameters = {'n_neighbors': [5, 10, 20], 'contamination': [0.01, 0.05, 0.1]}
    clf = GridSearchCV(LocalOutlierFactor(), parameters, cv=5, scoring=make_scorer(roc_auc_score))
    clf.fit(df[selected_attributes])
    y_pred = clf.best_estimator_.fit_predict(df[selected_attributes])
    num_anomalies = np.sum(y_pred == -1)

    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    # Visualization
    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-clf.best_estimator_.negative_outlier_factor_,  # Use negative LOF scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Local Outlier Factor Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": "Local Outlier Factor",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    # Display the DataFrame
    st.subheader("Local Outlier Factor (LOF) Evaluation Metrics")
    st.write(df_evaluation_results)
    st.plotly_chart(anomaly_score_scatter_fig)
    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    

    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key=f"download_outliers_LocalOutlierFactor"
    )
def anomaly_detection_elliptic_envelope(df, selected_attributes):
    parameters = {'contamination': [0.01, 0.05, 0.1], 'support_fraction': [0.5, 0.7, 0.9]}
    clf = GridSearchCV(EllipticEnvelope(), parameters, cv=5)
    clf.fit(df[selected_attributes])

    y_pred = clf.predict(df[selected_attributes])

    num_anomalies = np.sum(y_pred == -1)

    f1 = f1_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([1] * (len(df) - num_anomalies) + [-1] * num_anomalies, y_pred).ravel()

    cm = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    cm_fig = ff.create_annotated_heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Anomaly'],
        y=['Actual Normal', 'Actual Anomaly'],
        colorscale='Viridis'
    )
    cm_fig.update_layout(title='Confusion Matrix Heatmap')

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    fpr, tpr, _ = roc_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    roc_curve_fig = px.area(
        x=fpr,
        y=tpr,
        title='Receiver Operating Characteristic (ROC) Curve',
        labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}
    )
    roc_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=-clf.decision_function(df[selected_attributes]),  # Use decision function scores as anomaly scores
        mode='markers',
        marker=dict(
            color=np.where(y_pred == -1, 'red', 'blue'),  # Color outliers red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Outlier Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": "Elliptic Envelope",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "F1-Score": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    # Display the DataFrame
    st.subheader("Elliptic Envelope Evaluation Metrics")
    st.write(df_evaluation_results)

    st.plotly_chart(cm_fig)
    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(roc_curve_fig)
    st.plotly_chart(anomaly_score_scatter_fig)

    outliers_df = df[y_pred == -1]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key="download_outliers_EllipticEnvelope"
    )
    
def anomaly_detection_grid_kmeans(df, selected_attributes):
    parameters = {'n_clusters': [2, 3, 4, 5], 'max_iter': [100, 200, 300]}
    clf = GridSearchCV(KMeans(), parameters, cv=5)
    clf.fit(df[selected_attributes])

    y_pred = clf.predict(df[selected_attributes])

    num_anomalies = np.sum(y_pred != clf.predict(df[selected_attributes]))

    precision = precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred, average='weighted')
    recall = recall_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred, average='weighted')
    accuracy = accuracy_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_auc = average_precision_score([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    mcc = matthews_corrcoef([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    tn, fp, fn, tp = confusion_matrix([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred, labels=[-1, 1]).ravel()

    

    precision_new, recall_new, _ = precision_recall_curve([-1] * num_anomalies + [1] * (len(df) - num_anomalies), y_pred)
    pr_curve_fig = px.area(
        x=recall_new,
        y=precision_new,
        title='Precision-Recall Curve',
        labels={'x': 'Recall', 'y': 'Precision'}
    )
    pr_curve_fig.update_layout(xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))

    anomaly_score_scatter_fig = go.Figure()
    centroids = clf.best_estimator_.cluster_centers_
    distances = np.linalg.norm(df[selected_attributes] - centroids[y_pred], axis=1)
    anomaly_score_scatter_fig.add_trace(go.Scatter(
        x=np.arange(len(y_pred)),
        y=distances,
        mode='markers',
        marker=dict(
            color=np.where(y_pred != clf.predict(df[selected_attributes]), 'red', 'blue'),  # Color anomalies red
            size=8,
            opacity=0.8
        ),
        showlegend=False
    ))
    anomaly_score_scatter_fig.update_layout(
        title='Anomaly Score Scatterplot',
        xaxis=dict(title='Data Point Index' or 'Sequence Number'),
        yaxis=dict(title='Anomaly Score')
    )

    # Display evaluation results
    evaluation_results = {
        "Algorithm": "KMeans",
        "Number of Anomalies": num_anomalies,
        "Total Data Points": len(df),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "PR AUC": pr_auc,
        "Matthews Correlation Coefficient": mcc,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
    }

    # Convert dictionary to DataFrame
    df_evaluation_results = pd.DataFrame.from_dict(evaluation_results, orient='index', columns=['Value'])

    # Display the DataFrame
    st.subheader("KMeans Grid Search CV Evaluation Metrics")
    st.write(df_evaluation_results)

    st.plotly_chart(pr_curve_fig)
    st.plotly_chart(anomaly_score_scatter_fig)

    outliers_df = df[y_pred != clf.predict(df[selected_attributes])]  # Extract outliers
    outliers_csv = outliers_df.to_csv(index=False)  # Convert outliers to CSV

    st.subheader("Download Anomalies")
    st.download_button(
        label="Download Outliers as CSV",
        data=outliers_csv,
        file_name='outliers.csv',
        mime='text/csv',
        key="download_outliers_KMeans"
    )
