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


def anomaly_detection_isolation_forest(df, selected_attributes, test_size):
    st.subheader("Manually Tune the Hyperparameters")
    # Define sliders for parameter selection
    n_estimators = st.slider("Number of Estimators", min_value=100, max_value=300, step=100, value=200)
    max_samples = st.slider("Max Samples", min_value=100, max_value=300, step=100, value=200)
    contamination = st.slider("Contamination", min_value=0.01, max_value=0.1, step=0.01, value=0.05)

    parameters = {'n_estimators': n_estimators, 'max_samples': max_samples, 'contamination': contamination}
    
    # Define a custom scorer
    custom_scorer = make_scorer(average_precision_score, needs_threshold=True)
    
    clf = IsolationForest(**parameters)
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
        y=-clf.decision_function(df[selected_attributes]),  # Use negative outlier scores as anomaly scores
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

    feature_importance = pd.DataFrame(clf.decision_function(df[selected_attributes]), columns=["Outlier Score"], index=df.index)
    feature_importance = feature_importance.abs().mean().sort_values(ascending=False)

    feature_importance_fig = px.bar(
        x=feature_importance.index,
        y=feature_importance.values,
        labels={'x': 'Feature', 'y': 'Mean Outlier Score'},
        title='Feature Importance'
    )

    anomaly_score_fig = px.histogram(
        x=clf.decision_function(df[selected_attributes]),
        title='Anomaly Score Distribution',
        labels={'x': 'Anomaly Score'}
    )

    st.subheader("Isolation Forest Manual Search Evaluation Metrics")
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

def anomaly_detection_one_class_svm(df, selected_attributes, test_size):
    # Define sliders for parameter selection
    st.subheader("Manually Tune the Hyperparameters")
    kernel = st.selectbox("Kernel", ['linear', 'rbf', 'poly'])
    gamma = st.selectbox("Gamma", ['auto', 'scale'])

    parameters = {'kernel': kernel, 'gamma': gamma}
    
    # Define a custom scorer
    custom_scorer = make_scorer(average_precision_score)
    
    clf = OneClassSVM(**parameters)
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

def anomaly_detection_manual_lof(df, selected_attributes):
    # Define sliders for parameter selection
    st.subheader("Manually Tune the Hyperparameters")
    n_neighbors = st.slider("Number of Neighbors", min_value=5, max_value=20, step=5, value=10)
    contamination = st.slider("Contamination", min_value=0.02, max_value=0.1, step=0.01, value=0.05)

    parameters = {'n_neighbors': n_neighbors, 'contamination': contamination}
    
    # Define a custom scorer
    custom_scorer = make_scorer(average_precision_score)
    
    clf = LocalOutlierFactor(**parameters)
    y_pred = clf.fit_predict(df[selected_attributes])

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
        y=-clf.negative_outlier_factor_,  # Use negative LOF scores as anomaly scores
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
    st.subheader("Manually Tune the Hyperparameters")
    # Define sliders for parameter selection
    contamination = st.slider("Contamination", min_value=0.03, max_value=0.1, step=0.01, value=0.05)
    support_fraction = st.slider("Support Fraction", min_value=0.5, max_value=0.9, step=0.1, value=0.7)

    parameters = {'contamination': contamination, 'support_fraction': support_fraction}
    
    clf = EllipticEnvelope(**parameters)
    y_pred = clf.fit_predict(df[selected_attributes])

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

def anomaly_detection_manual_kmeans(df, selected_attributes):
    # Define sliders for parameter selection
    st.subheader("Manually Tune the Hyperparameters")
    n_clusters = st.slider("Number of Clusters", min_value=2, max_value=5, step=1, value=2)
    max_iter = st.slider("Maximum Number of Iterations", min_value=100, max_value=300, step=100, value=100)

    parameters = {'n_clusters': n_clusters, 'max_iter': max_iter}
    
    clf = KMeans(**parameters)
    y_pred = clf.fit_predict(df[selected_attributes])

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
    centroids = clf.cluster_centers_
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
