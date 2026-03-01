import streamlit as st
import pandas as pd
import os
import numpy as np
import pickle
import base64
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, MinMaxScaler, LabelEncoder, OrdinalEncoder, RobustScaler, MaxAbsScaler, QuantileTransformer, PowerTransformer, Normalizer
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
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import mean_squared_error, mean_absolute_error,  r2_score
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet, BayesianRidge, HuberRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import plotly.graph_objects as go
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import RandomizedSearchCV
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.metrics import roc_curve, accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn import metrics
import plotly.figure_factory as ff
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import label_binarize
from scipy.stats import randint, uniform
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, SpectralClustering
import seaborn as sns
import plotly.express as px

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
def median_absolute_deviation(data):
    median = np.median(data)
    deviations = np.abs(data - median)
    return np.median(deviations)

def outlier_detection(df, attr, outlier_option, st):
    data_column = df[attr]
    if outlier_option == 'None':
        return df
    if outlier_option == 'Z_Score':
        z_threshold = st.number_input(f"Enter Z-Score threshold for {attr} (default: 2.0):", value=2.0)
        z_scores = np.abs(zscore(data_column))
        outlier_mask = (z_scores > z_threshold) | (z_scores < -z_threshold)
    elif outlier_option == 'Modified_Z_Score':
        modified_z_threshold = st.number_input(f"Enter Modified Z-Score threshold for {attr} (default: 3.0):", value=3.0)
        median = data_column.median()
        median_absolute_deviation_value = median_absolute_deviation(data_column)
        modified_z_scores = np.abs(0.6745 * (data_column - median) / median_absolute_deviation_value)
        outlier_mask = modified_z_scores > modified_z_threshold
    elif outlier_option == 'IQR':
        iqr_multiplier = st.number_input(f"Enter IQR multiplier for {attr} (default: 1.5):", value=1.5)
        Q1 = data_column.quantile(0.25)
        Q3 = data_column.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR
        outlier_mask  = (data_column < lower_bound) | (data_column > upper_bound)
    elif outlier_option == 'KMeans':
        num_clusters = st.number_input(f"Enter number of clusters for KMeans in {attr} (default: 2):", value=2)
        kmeans = KMeans(n_clusters=num_clusters)
        outlier_mask  = (kmeans.fit_predict(data_column.values.reshape(-1, 1)) != kmeans.predict(data_column.values.reshape(-1, 1)))
    elif outlier_option == 'DBSCAN':
        eps_value = st.number_input(f"Enter epsilon value for DBSCAN in {attr} (default: 0.5):", value=0.5)
        min_samples = st.number_input(f"Enter min samples for DBSCAN in {attr} (default: 5):", value=5)
        dbscan = DBSCAN(eps=eps_value, min_samples=min_samples)
        outlier_mask  = dbscan.fit_predict(data_column.values.reshape(-1, 1)) == -1
    elif outlier_option == 'Isolation_Forest':
        num_estimators = st.number_input(f"Enter number of estimators for Isolation Forest in {attr} (default: 100):", value=100)
        contamination_value = st.number_input(f"Enter contamination value for Isolation Forest in {attr} (default: 0.05):", value=0.05)
        isolation_forest = IsolationForest(n_estimators=num_estimators, contamination=contamination_value)
        outlier_mask  = isolation_forest.fit_predict(data_column.values.reshape(-1, 1)) == -1
    elif outlier_option == 'SVM':
        nu_value = st.number_input(f"Enter nu value for One-Class SVM in {attr} (default: 0.05):", value=0.05)
        svm = OneClassSVM(kernel='rbf', nu=nu_value)
        outlier_mask= svm.fit_predict(data_column.values.reshape(-1, 1)) == -1
    elif outlier_option == 'LOF':
        n_neighbors_value = st.number_input(f"Enter number of neighbors for LOF in {attr} (default: 20):", value=20)
        lof = LocalOutlierFactor(n_neighbors=n_neighbors_value)
        outlier_mask = lof.fit_predict(data_column.values.reshape(-1, 1)) == -1
    return outlier_mask 

def impute_outliers(df, attr, outliers_mask, impute_method, st):
    if impute_method == "None":
        return df   
    # Extract features (X) and target variable (y)
    X = df.drop(columns=[attr])
    y = df[attr]
    # Extract clean data for training the imputation model
    X_cleaned = X[~outliers_mask]
    y_cleaned = y[~outliers_mask]
    # Check if there are any missing values in the target variable
    if y_cleaned.isnull().sum() > 0:
        st.warning(f"Target variable '{attr}' contains missing values in the clean data.")
    # Impute outliers based on the selected method
    if np.issubdtype(df[attr].dtype, np.number):
        if impute_method == "Mean":
            mean_without_outliers = df[attr][~outliers_mask].mean()
            df.loc[outliers_mask, attr] = mean_without_outliers
        elif impute_method == "Median":
            median_without_outliers = df[attr][~outliers_mask].median()
            df.loc[outliers_mask, attr] = median_without_outliers
        elif impute_method == "Mode":
            mode_without_outliers = df[attr][~outliers_mask].mode().iloc[0]
            df.loc[outliers_mask, attr] = mode_without_outliers
        elif impute_method == "Random":
            if df[attr].dtype == "bool":
                df.loc[outliers_mask, attr] = np.random.choice([True, False], size=outliers_mask.sum(), replace=True)
            else:
                df.loc[outliers_mask, attr] = np.random.choice(df[attr][~outliers_mask].dropna(), size=outliers_mask.sum(), replace=True)
        elif impute_method == "K-Nearest Neighbors":
            imputer = KNNImputer(n_neighbors=5)
            X_imputed = imputer.fit_transform(X)
            df[attr] = np.where(outliers_mask, X_imputed[:, X.columns.get_loc(attr)], df[attr])
        elif impute_method == "Remove Column":
            df.drop(columns=[attr], inplace=True)
        elif impute_method == "Remove Row":
            df = df[~outliers_mask]
    return df

def remove_outliers(df, st):
    key_counter = 0   
    # Create a single expander for all columns
    with st.expander("Options for Outlier Detection and Imputation"):
        for attr in df.columns:
            outlier_option_key = f"outlier_option_{attr}"
            outlier_option = st.selectbox(
                f"Choose outlier detection technique for {attr}:",
                ["None", "Z_Score", "Modified_Z_Score", "IQR", "KMeans", "DBSCAN", "Isolation_Forest", "SVM", "LOF"],
                key=outlier_option_key)
            if outlier_option != "None":
                outliers_mask = outlier_detection(df, attr, outlier_option, st)
                num_outliers = outliers_mask.sum()
                st.write(f"Number of outliers detected in {attr}: {num_outliers}")
                if num_outliers > 0:
                    # Generate a unique key for impute_option
                    impute_option_key = f"impute_option_{attr}_{outlier_option}_{key_counter}"
                    key_counter += 1
                    # Check if the attribute is in the DataFrame columns
                    if attr in df.columns:
                        # Check the data type and select imputation technique accordingly
                        if df[attr].dtype == "bool" or set(df[attr].unique()) == {0, 1}:
                            impute_option = st.selectbox(
                                f"Choose imputation technique for {attr} outliers:",
                                ["None", "Mode", "Random", "Remove Column", "Remove Row"],
                                key=f"{impute_option_key}_bool")
                        elif np.issubdtype(df[attr].dtype, np.number):
                            impute_option = st.selectbox(
                                f"Choose numeric imputation technique for {attr} outliers:",
                                ["None", "Mean", "Median", "Mode", "Random", "K-Nearest Neighbors", "Remove Column", "Remove Row"],
                                key=f"{impute_option_key}_num")
                        else:
                            # Handle the case where the column does not exist
                            st.write(f"Column '{attr}' does not exist in the DataFrame.")
                            impute_option = "None"

                        df = impute_outliers(df, attr, outliers_mask, impute_option, st)
                        st.write(f"Outliers in {attr} imputed with {impute_option}.")

                        # Checkbox to display outliers table after imputation
                        checkbox_label = f"Display outliers table after imputation for {attr}"
                        display_outliers_table_key = f"display_outliers_table_{attr}"  # Unique key for the checkbox
                        display_outliers_table = st.checkbox(checkbox_label, key=display_outliers_table_key)

                        if display_outliers_table:
                            outliers_table = pd.DataFrame({
                                "Index": df.index[outliers_mask],
                                "Value": df[attr][outliers_mask]
                            })
                            st.write(outliers_table)

                    else:
                        st.write(f"Column '{attr}' does not exist in the DataFrame.")

                else:
                    st.write(f"No outliers detected in {attr}.")

            else:
                st.write(f"No outlier detection technique chosen for {attr}.")
    return df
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
def save_and_download_model(model, algorithm):
    # Save the trained model using pickle
    pickle_filename = f"{algorithm.lower().replace(' ', '_')}_model.pkl"
    with open(pickle_filename, 'wb') as model_file:
        pickle.dump(model, model_file)

    # Download button for the trained model
    st.subheader("Download Trained Model")
    st.write(f"Click the button below to download the {algorithm} model.")
    download_button = st.button(f"Download {algorithm} Model", key=f"download_{algorithm}_button")

    if download_button:
        with open(pickle_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{pickle_filename}">Download {pickle_filename}</a>', unsafe_allow_html=True)

    return pickle_filename

def perform_regression(df, selected_features, target_feature, test_size, algorithm):
    # Split the data into features and target
    X = df[selected_features]
    y = df[target_feature]
    st.set_option('deprecation.showPyplotGlobalUse', False)
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Initialize the selected regression algorithm
    if algorithm == "Linear Regression":
        model = LinearRegression()
    elif algorithm == "Lasso Regression":
        model = Lasso()
    elif algorithm == "Ridge Regression":
        model = Ridge()
    elif algorithm == "Decision Tree Regression":
        model = DecisionTreeRegressor()
    elif algorithm == "Random Forest Regression":
        model = RandomForestRegressor()
    elif algorithm == "SVR":
        model = SVR()
    elif algorithm == "Gradient Boosting Regression":
        model = GradientBoostingRegressor()
    elif algorithm == "XGBoost Regression":
        model = XGBRegressor()
    elif algorithm == "CatBoost Regression":
        model = CatBoostRegressor(silent=True)
    elif algorithm == "ElasticNet Regression":
        model = ElasticNet()
    elif algorithm == "Bayesian Ridge Regression":
        model = BayesianRidge()
    elif algorithm == "Huber Regression":
        model = HuberRegressor()
        # Fit the model on the training data
    model.fit(X_train, y_train)

    # Make predictions on the test set
    predictions = model.predict(X_test)
    # Calculate additional metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    # Create a dictionary for the evaluation metrics
    metrics_data = {
        'Metric': ['Mean Absolute Error (MAE)', 'Mean Squared Error (MSE)', 
                'Root Mean Squared Error (RMSE)', 'R^2 Score'],
        'Value': [mae, mse, rmse, r2]
    }

    # Create a DataFrame from the metrics_data dictionary
    metrics_df = pd.DataFrame(metrics_data)

    # Display the evaluation metrics table
    st.write("Evaluation Metrics:")
    st.write(metrics_df)

    # Scatter plot: Predicted vs Actuals with Best Fit Line
    y_pred = model.predict(X_test)
    scatter_plot = go.Figure()
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_pred.flatten(), mode='markers', name='Predicted vs Actual'))
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_test.values.flatten(), mode='lines', name='Perfect Prediction'))
    scatter_plot.update_layout(title=f"{algorithm} - Predicted vs Actuals", xaxis_title="Actual", yaxis_title="Predicted")

    # Display the plot using st.plotly_chart(scatter_plot)
    st.plotly_chart(scatter_plot)
    pickle_filename = save_and_download_model(model, algorithm)

    # Return metrics and pickle filename
    return metrics_df
def save_and_download_model(model, algorithm):
    # Save the trained model using pickle
    tuned_filename = f"{algorithm.lower().replace(' ', '_')}_model.pkl"
    with open(tuned_filename, 'wb') as model_file:
        pickle.dump(model, model_file)

    # Download button for the trained model
    st.subheader("Download Model")
    st.write(f"Click the button below to download the {algorithm} model.")
    download_button = st.button(f"Download {algorithm} Models", key=f"download_{algorithm}_button")

    if download_button:
        with open(tuned_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{tuned_filename}">Download {tuned_filename}</a>', unsafe_allow_html=True)

    return tuned_filename

models = {
        "Linear Regression": (LinearRegression(), {'fit_intercept': [True, False]}),
        "Lasso Regression": (Lasso(), {'alpha': [0.1, 0.5, 1.0, 2.0]}),
        "Ridge Regression": (Ridge(), {'alpha': [0.1, 0.5, 1.0, 2.0]}),
        "ElasticNet Regression": (ElasticNet(), {'alpha': [0.1, 0.5, 1.0, 2.0], 'l1_ratio': [0.1, 0.5, 0.7, 0.9]}),
        "Bayesian Ridge Regression": (BayesianRidge(), {'alpha_1': [1e-6, 1e-5, 1e-4], 'alpha_2': [1e-6, 1e-5, 1e-4], 'lambda_1': [1e-6, 1e-5, 1e-4], 'lambda_2': [1e-6, 1e-5, 1e-4]}),
        "Huber Regression": (HuberRegressor(), {'alpha': [0.0001, 0.001, 0.01], 'epsilon': [1.1, 1.35, 1.5]}),
        "Decision Tree Regression": (DecisionTreeRegressor(), {'max_depth': [None, 5, 10, 20]}),
        "Random Forest Regression": (RandomForestRegressor(), {'n_estimators': [100, 200, 300], 'max_depth': [None, 5, 10, 20]}),
        "SVR": (SVR(), {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']}),
        "Gradient Boosting Regression": (GradientBoostingRegressor(), {'n_estimators': [100, 200, 300], 'learning_rate': [0.1, 0.01, 0.001], 'max_depth': [3, 5, 10]}),
        "XGBoost Regression": (XGBRegressor(), {'n_estimators': [100, 200, 300], 'learning_rate': [0.1, 0.01, 0.001], 'max_depth': [3, 5, 10]}),
        "CatBoost Regression": (CatBoostRegressor(silent=True), {'iterations': [100, 200, 300], 'learning_rate': [0.1, 0.01, 0.001], 'depth': [3, 5, 10]})
    }

def perform_regression_with_grid_search(X_train, y_train, X_test, y_test, algorithm):    
    model, param_grid = models.get(algorithm, (None, None))
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None, None, None, None, None
    
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_estimator = grid_search.best_estimator_
    best_params = grid_search.best_params_

    y_pred_train = best_estimator.predict(X_train)
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)

    y_pred_test = best_estimator.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)

    st.subheader(f"{model} Evaluation Metrics")
    st.write({"Best Parameters": best_params,
    "Training MSE": train_mse,
    "Training MAE": train_mae,
    "Training R^2": train_r2,
    "Testing MSE":test_mse,
    "Testing MAE": test_mae,
    "Testing R^2": test_r2})
    # Scatter plot: Predicted vs Actuals with Best Fit Line
    scatter_plot = go.Figure()
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_pred_test.flatten(), mode='markers', name='Predicted vs Actual'))
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_test.values.flatten(), mode='lines', name='Perfect Prediction'))
    scatter_plot.update_layout(title=f"{algorithm} - Predicted vs Actuals", xaxis_title="Actual", yaxis_title="Predicted")

    # Display the plot using st.plotly_chart(scatter_plot)
    st.plotly_chart(scatter_plot)

    # Add a button to download the pickle file
    tuned_filename = f"{algorithm.lower().replace(' ', '_')}_model.pkl"
    with open(tuned_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Model"
    download_button_key = f"download_model_button_{algorithm.replace(' ', '_')}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(tuned_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{tuned_filename} grid search">Download {tuned_filename}</a>', unsafe_allow_html=True)

def perform_regression_with_random_search(X_train, y_train, X_test, y_test, algorithm):
    # Get model and parameter grid
    model, param_grid = models.get(algorithm, (None, None))
    
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None, None, None, None, None, None, None
    
    # Perform randomized search
    random_search = RandomizedSearchCV(model, param_distributions=param_grid, n_iter=10, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    random_search.fit(X_train, y_train)
    
    # Get best estimator and parameters
    best_estimator = random_search.best_estimator_
    best_params = random_search.best_params_

    # Calculate evaluation metrics on training set
    y_pred_train = best_estimator.predict(X_train)
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)

    # Calculate evaluation metrics on testing set
    y_pred_test = best_estimator.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)

    st.subheader(f"{model} Evaluation Metrics")
    st.write({"Best Parameters": best_params,
    "Training MSE": train_mse,
    "Training MAE": train_mae,
    "Training R^2": train_r2,
    "Testing MSE":test_mse,
    "Testing MAE": test_mae,
    "Testing R^2": test_r2})
    # Scatter plot: Predicted vs Actuals with Best Fit Line
    scatter_plot = go.Figure()
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_pred_test.flatten(), mode='markers', name='Predicted vs Actual'))
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_test.values.flatten(), mode='lines', name='Perfect Prediction'))
    scatter_plot.update_layout(title=f"{algorithm} - Predicted vs Actuals", xaxis_title="Actual", yaxis_title="Predicted")

    # Display the plot using st.plotly_chart(scatter_plot)
    st.plotly_chart(scatter_plot)
    # Add a button to download the pickle file
    hyper_filename = f"{algorithm.lower().replace(' ', '_')}_modelk.pkl"
    with open(hyper_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Random SearchCV Tuned Model"
    download_button_key = f"download_modell_button_{algorithm.replace(' ', '_')}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(hyper_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{hyper_filename} randomsearchcv">Download {hyper_filename}</a>', unsafe_allow_html=True)

def perform_regression_with_bayesian_optimization(X_train, y_train, X_test, y_test, algorithm):
    models = {
        "Linear Regression": (LinearRegression(), {'fit_intercept': Categorical([True, False])}),
        "Lasso Regression": (Lasso(), {'alpha': Real(1e-6, 1e+6, prior='log-uniform')}),
        "Ridge Regression": (Ridge(), {'alpha': Real(1e-6, 1e+6, prior='log-uniform')}),
        "ElasticNet Regression": (ElasticNet(), {'alpha': Real(1e-6, 1e+6, prior='log-uniform'), 'l1_ratio': Real(0.1, 0.9, prior='uniform')}),
        "Bayesian Ridge Regression": (BayesianRidge(), {'alpha_1': Real(1e-10, 1e-3, prior='log-uniform'), 'alpha_2': Real(1e-10, 1e-3, prior='log-uniform'), 'lambda_1': Real(1e-10, 1e-3, prior='log-uniform'), 'lambda_2': Real(1e-10, 1e-3, prior='log-uniform')}),
        "Huber Regression": (HuberRegressor(), {'alpha': Real(1e-6, 1e+6, prior='log-uniform'), 'epsilon': Real(1.1, 1.5, prior='uniform')}),
        "Decision Tree Regression": (DecisionTreeRegressor(), {'max_depth': Integer(1, 20)}),
        "Random Forest Regression": (RandomForestRegressor(), {'n_estimators': Integer(100, 300), 'max_depth': Integer(1, 20)}),
        "SVR": (SVR(), {'C': Real(1e-6, 1e+6, prior='log-uniform'), 'gamma': Categorical(['scale', 'auto'])}),
        "Gradient Boosting Regression": (GradientBoostingRegressor(), {'n_estimators': Integer(100, 300), 'learning_rate': Real(0.01, 0.1, prior='uniform'), 'max_depth': Integer(3, 10)}),
        "XGBoost Regression": (XGBRegressor(), {'n_estimators': Integer(100, 300), 'learning_rate': Real(0.01, 0.1, prior='uniform'), 'max_depth': Integer(3, 10)}),
        "CatBoost Regression": (CatBoostRegressor(silent=True), {'iterations': Integer(100, 300), 'learning_rate': Real(0.01, 0.1, prior='uniform'), 'depth': Integer(3, 10)})
    }
    
    model, param_space= models.get(algorithm, (None, None))
    
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None, None, None, None, None, None, None
    
    bayes_search = BayesSearchCV(model, param_space, n_iter=10, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    bayes_search.fit(X_train, y_train)
    
    best_estimator = bayes_search.best_estimator_
    best_params = bayes_search.best_params_

    y_pred_train = best_estimator.predict(X_train)
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)

    y_pred_test = best_estimator.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)
    
    st.subheader(f"{model} Evaluation Metrics")
    st.write({"Best Parameters": best_params,
    "Training MSE": train_mse,
    "Training MAE": train_mae,
    "Training R^2": train_r2,
    "Testing MSE":test_mse,
    "Testing MAE": test_mae,
    "Testing R^2": test_r2})
    # Scatter plot: Predicted vs Actuals with Best Fit Line
    scatter_plot = go.Figure()
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_pred_test.flatten(), mode='markers', name='Predicted vs Actual'))
    scatter_plot.add_trace(go.Scatter(x=y_test.values.flatten(), y=y_test.values.flatten(), mode='lines', name='Perfect Prediction'))
    scatter_plot.update_layout(title=f"{algorithm} - Predicted vs Actuals", xaxis_title="Actual", yaxis_title="Predicted")

    # Display the plot using st.plotly_chart(scatter_plot)
    st.plotly_chart(scatter_plot)

    # Add a button to download the pickle file
    hyperparameter_filename = f"{algorithm.lower().replace(' ', '_')}_modeled.pkl"
    with open(hyperparameter_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Bayesian SearchCV Modele"
    download_button_key = f"download_modeled_button_{algorithm.replace(' ', '_')}"  # Ensure unique key
    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(hyperparameter_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{hyperparameter_filename} bayesian searchcv">Download {hyperparameter_filename}</a>', unsafe_allow_html=True)

def plot_confusion_matrix(conf_matrix):
    num_classes = len(conf_matrix)
    labels = [f'Class {i}' for i in range(num_classes)]

    fig = ff.create_annotated_heatmap(z=conf_matrix,
                                      x=labels,
                                      y=labels,
                                      colorscale='Viridis')
    fig.update_layout(title='Confusion Matrix',
                      xaxis=dict(title='Predicted label'),
                      yaxis=dict(title='True label'))
    st.plotly_chart(fig)

def perform_classification(df, selected_features, target_feature, test_size, algorithm):
# Add any other clustering algorithms as needed
    # Split the data into features and target
    X = df[selected_features]
    y = df[target_feature]
    st.set_option('deprecation.showPyplotGlobalUse', False)
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Initialize the selected classification algorithm
    if algorithm == "Decision Tree Classification":
        model = DecisionTreeClassifier()
    elif algorithm == "Random Forest Classification":
        model = RandomForestClassifier()
    elif algorithm == "Logistic Regression Classification":
        model = LogisticRegression()
    elif algorithm == "SVM Classification":
        model = SVC()
    elif algorithm == "KNN Classification":
        model = KNeighborsClassifier()
    elif algorithm == "Naive Bayes Classification":
        model = GaussianNB()
    elif algorithm == "XGBoost Classification":
        model = XGBClassifier()
    elif algorithm == "CatBoost Classification":
        model = CatBoostClassifier(silent=True)
    elif algorithm == "Ensemble Classification":
        # Example: Using a voting classifier as an ensemble
        model1 = RandomForestClassifier()
        model2 = LogisticRegression()
        model3 = GaussianNB()
        model = VotingClassifier(estimators=[('rf', model1), ('lr', model2), ('nb', model3)], voting='hard')
    elif algorithm == "LDA Classification":
        model = LinearDiscriminantAnalysis()
    # Add any other classification algorithms as needed

    # Fit the model on the training data
    model.fit(X_train, y_train)

    # Make predictions on the test set
    predictions = model.predict(X_test)

    # Calculate additional metrics
    accuracy = accuracy_score(y_test, predictions)
    classification_report_str = classification_report(y_test, predictions)

    # Display metrics using Streamlit components
    st.write(f"### {algorithm} Metrics:")
    st.write("Accuracy:", accuracy)
    st.write("Classification Report:")
    st.code(classification_report_str)
    confusion_matrix = metrics.confusion_matrix(y_test, predictions)

    # Display colorful confusion matrix using Plotly
    plot_confusion_matrix(confusion_matrix)

    if len(y_test.value_counts()) == 2:
     # Binary classification
        fpr, tpr, thresholds = roc_curve(y_test, predictions)
    else:  # Multiclass classification
        y_test_binarized = label_binarize(y_test, classes=model.classes_)
        predictions_binarized = label_binarize(predictions, classes=model.classes_)
        n_classes = y_test_binarized.shape[1]
        fpr = dict()
        tpr = dict()
        thresholds = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], thresholds[i] = roc_curve(y_test_binarized[:, i], predictions_binarized[:, i])
    pickle_filename = save_and_download_model(model, algorithm)

    # Return metrics and model
    return {
        "Algorithm": algorithm,
        "Accuracy": accuracy,
        "Classification Report": classification_report_str,
        "Confusion Matrix": confusion_matrix,
        "Model": model,
        "Pickle Filename": pickle_filename,
        "ROC Curve": {
        "False Positive Rate": fpr,
        "True Positive Rate": tpr,
        "Thresholds": thresholds
    }
    }

models_classification = {
    "Decision Tree Classification": (DecisionTreeClassifier(), {'criterion': ['gini', 'entropy'], 'splitter': ['best', 'random'], 'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}),
    "Random Forest Classification": (RandomForestClassifier(), {'n_estimators': [100, 200, 300], 'criterion': ['gini', 'entropy'], 'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]}),
    "Logistic Regression Classification": (LogisticRegression(), {'penalty': ['l1', 'l2', 'elasticnet', 'none'], 'C': [0.1, 1, 10], 'solver': ['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga'], 'max_iter': [100, 200, 300]}),
    "SVM Classification": (SVC(), {'C': [0.1, 1, 10], 'kernel': ['linear', 'poly', 'rbf', 'sigmoid'], 'degree': [2, 3, 4], 'gamma': ['scale', 'auto']}), 
    "KNN Classification": (KNeighborsClassifier(), {'n_neighbors': [3, 5, 10], 'weights': ['uniform', 'distance'], 'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'], 'leaf_size': [30, 40, 50]}),
    "Naive Bayes Classification": (GaussianNB(), {}),
    "XGBoost Classification": (XGBClassifier(), {'n_estimators': [100, 200, 300], 'learning_rate': [0.1, 0.01, 0.001], 'max_depth': [3, 5, 10], 'gamma': [0, 0.1, 0.2], 'subsample': [0.6, 0.8, 1.0], 'colsample_bytree': [0.6, 0.8, 1.0]}),
    "CatBoost Classification": (CatBoostClassifier(silent=True), {'iterations': [100, 200, 300], 'learning_rate': [0.1, 0.01, 0.001], 'depth': [3, 5, 10]}),
    "Ensemble Classification": (VotingClassifier(estimators=[('rf', RandomForestClassifier()), ('lr', LogisticRegression()), ('nb', GaussianNB())], voting='hard'), {}),
    "LDA Classification": (LinearDiscriminantAnalysis(), {})
}

def perform_classification_with_grid_search(X_train, y_train, X_test, y_test, algorithm):
    model, param_grid = models_classification.get(algorithm, (None, None))
    
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None, None, None, None, None, None, None, None
    
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_estimator = grid_search.best_estimator_
    best_params = grid_search.best_params_

    y_pred_train = best_estimator.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred_train)
    train_precision = precision_score(y_train, y_pred_train, average='weighted')
    train_recall = recall_score(y_train, y_pred_train, average='weighted')
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')

    y_pred_test = best_estimator.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, average='weighted')
    test_recall = recall_score(y_test, y_pred_test, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')
    st.subheader(f"{model} Evaluation Metrics")
    st.write({
        "Best Hyperparameters": best_params,
        "Train Accuracy": train_accuracy,
        "Train Precision": train_precision,
        "Train Recall": train_recall,
        "Train F1 Score": train_f1,
        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1 Score": test_f1
    })

    tuned_filename = f"{algorithm.lower().replace(' ', '_')}_classification_model.pkl"
    with open(tuned_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    
    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Grid Search Tuned Model"
    download_button_key = f"download_model_button_{algorithm.replace(' ', '_')}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(tuned_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{tuned_filename} grid search">Download {tuned_filename}</a>', unsafe_allow_html=True)
import uuid

def perform_classification_with_random_search(X_train, y_train, X_test, y_test, algorithm):
    model, param_dist = models_classification.get(algorithm, (None, None))
    
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None
    
    random_search = RandomizedSearchCV(model, param_distributions=param_dist, n_iter=100, cv=5, scoring='accuracy', n_jobs=-1)
    random_search.fit(X_train, y_train)
    
    best_estimator = random_search.best_estimator_
    best_params = random_search.best_params_

    y_pred_train = best_estimator.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred_train)
    train_precision = precision_score(y_train, y_pred_train, average='weighted')
    train_recall = recall_score(y_train, y_pred_train, average='weighted')
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')

    y_pred_test = best_estimator.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, average='weighted')
    test_recall = recall_score(y_test, y_pred_test, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')
    st.subheader(f"{model} Evaluation Metrics")
    st.write({
        "Best Hyperparameters": best_params,
        "Train Accuracy": train_accuracy,
        "Train Precision": train_precision,
        "Train Recall": train_recall,
        "Train F1 Score": train_f1,
        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1 Score": test_f1
    })

    random_filename = f"{algorithm.lower().replace(' ', '_')}_classification_models.pkl"
    with open(random_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    
    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")
    download_button_label = f"Download {algorithm} Random Search Tuned Model"
    download_button_key = f"download_models_button_{algorithm.replace(' ', '_')}_{uuid.uuid4()}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)
    if download_button:
        with open(random_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{random_filename} random search">Download {random_filename}</a>', unsafe_allow_html=True)

def perform_classification_with_bayesian_optimization(X_train, y_train, X_test, y_test, algorithm):
    model, param_space = models_classification.get(algorithm, (None, None))
    
    if model is None:
        print(f"Invalid algorithm: {algorithm}")
        return None
    
    bayes_search = BayesSearchCV(
        model, 
        search_spaces=param_space, 
        n_iter=50, 
        cv=5, 
        scoring='accuracy', 
        n_jobs=-1
    )
    bayes_search.fit(X_train, y_train)
    
    best_estimator = bayes_search.best_estimator_
    best_params = bayes_search.best_params_

    y_pred_train = best_estimator.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred_train)
    train_precision = precision_score(y_train, y_pred_train, average='weighted')
    train_recall = recall_score(y_train, y_pred_train, average='weighted')
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')

    y_pred_test = best_estimator.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, average='weighted')
    test_recall = recall_score(y_test, y_pred_test, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')
    st.subheader(f"{model} Evaluation Metrics")
    st.write({
        "Best Hyperparameters": best_params,
        "Train Accuracy": train_accuracy,
        "Train Precision": train_precision,
        "Train Recall": train_recall,
        "Train F1 Score": train_f1,
        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1 Score": test_f1
    })

    bayesian_filename = f"{algorithm.lower().replace(' ', '_')}_classification_models.pkl"
    with open(bayesian_filename, 'wb') as file:
        pickle.dump(best_estimator, file)

    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Bayesian Optimization Tuned Model"
    download_button_key = f"download_models_button_{algorithm.replace(' ', '_')}_bayesian"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(bayesian_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{bayesian_filename} bayesian">Download {bayesian_filename}</a>', unsafe_allow_html=True)
   
 
def calculate_dunn_index(X, cluster_labels):
    # Initialize variables
    min_inter_cluster_distance = np.inf
    max_intra_cluster_distance = 0
    
    # Calculate minimum inter-cluster distance
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            if cluster_labels[i] != cluster_labels[j]:
                distance = np.linalg.norm(X[i] - X[j])
                if distance < min_inter_cluster_distance:
                    min_inter_cluster_distance = distance

    # Calculate maximum intra-cluster distance
    for cluster in np.unique(cluster_labels):
        cluster_points = X[cluster_labels == cluster]
        if len(cluster_points) > 1:
            nbrs = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(cluster_points)
            distances, _ = nbrs.kneighbors(cluster_points)
            max_distance = distances[:, 1].max()
            if max_distance > max_intra_cluster_distance:
                max_intra_cluster_distance = max_distance

    # Calculate Dunn Index
    if max_intra_cluster_distance != 0:
        dunn_index = min_inter_cluster_distance / max_intra_cluster_distance
    else:
        dunn_index = np.nan
        
    return dunn_index
def perform_clustering(df, selected_features, n_clusters, algorithm):
    # Extract features
    X = df[selected_features]
    if X.empty:
        st.warning("Selected features are empty. Please make sure the input data contains valid features.")
        return None

    # Initialize the selected clustering algorithm
    if algorithm == "KMeans":
        model = KMeans(n_clusters=n_clusters)
    elif algorithm == "Agglomerative":
        model = AgglomerativeClustering(n_clusters=n_clusters)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=0.5, min_samples=5)
    elif algorithm == "MeanShift":
        model = MeanShift()
    elif algorithm == "Spectral":
        model = SpectralClustering(n_clusters=n_clusters)

    # Fit the model
    cluster_labels = model.fit_predict(X)

    # Add cluster labels to DataFrame
    df['Cluster'] = cluster_labels

    # Calculate evaluation metrics
    metrics = {}
    if len(np.unique(cluster_labels)) > 1:
        metrics["Silhouette Score"] = silhouette_score(X, cluster_labels)
        metrics["Davies-Bouldin Index"] = davies_bouldin_score(X, cluster_labels)
        metrics["Calinski-Harabasz Index"] = calinski_harabasz_score(X, cluster_labels)
        metrics["Dunn Index"] = calculate_dunn_index(X.values, cluster_labels)
    else:
        st.warning("Only one cluster present. Some metrics cannot be computed.")
    
    # Create a DataFrame to store evaluation metrics
    metrics_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    # Print the evaluation metrics table
    st.subheader(f"{model} Evaluation Metrics")
    st.write(metrics_df)

    # Plot clusters using Plotly
    fig = px.scatter(df, x=selected_features[0], y=selected_features[1], color='Cluster',
                     title=f"{algorithm} Clustering")
    fig.update_layout(xaxis_title="Features", yaxis_title="Clusters")
    
    st.plotly_chart(fig)

    pickle_filename = save_and_download_model(model, algorithm)

    # Return evaluation metrics
    return metrics_df
models_clustering = {
    "KMeans": (KMeans(), {'n_clusters': [2, 3, 4, 5, 6]}),
    "Agglomerative": (AgglomerativeClustering(), {'n_clusters': [2, 3, 4, 5, 6], 'linkage': ['ward', 'complete', 'average', 'single']}),
    "DBSCAN": (DBSCAN(), {'eps': [0.1, 0.5, 1.0], 'min_samples': [3, 5, 10]}),
    "MeanShift": (MeanShift(), {'bandwidth': [0.1, 0.5, 1.0]}),
    "Spectral": (SpectralClustering(), {'n_clusters': [2, 3, 4, 5, 6], 'affinity': ['nearest_neighbors', 'rbf', 'precomputed']})
}

def perform_clustering_with_grid_search(df, selected_features, algorithm):
    model, param_grid = models_clustering[algorithm]

    # Creating GridSearchCV object
    grid_search = GridSearchCV(model, param_grid, scoring='neg_mean_squared_error', cv=5)

    # Fitting the data to perform grid search
    grid_search.fit(df[selected_features])

    # Best parameters and best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    # Additional evaluation metrics
    labels = grid_search.best_estimator_.fit_predict(df[selected_features])
    silhouette = silhouette_score(df[selected_features], labels)
    davies_bouldin = davies_bouldin_score(df[selected_features], labels)
    calinski_harabasz = calinski_harabasz_score(df[selected_features], labels)

    # Displaying metrics
    st.subheader(f"{model} Evaluation Metrics")
    st.write("Best Parameters:", best_params)
    st.write("Silhouette Score:", silhouette)
    st.write("Davies-Bouldin Score:", davies_bouldin)
    st.write("Calinski-Harabasz Score:", calinski_harabasz)
    df['Cluster'] = labels
    fig = px.scatter(df, x=selected_features[0], y=selected_features[1], color='Cluster',
                     title=f"{algorithm} Clustering")
    fig.update_layout(xaxis_title="Features", yaxis_title="Clusters")
    st.plotly_chart(fig)
    
    tuned_filename = f"{algorithm.lower().replace(' ', '_')}_model_{best_score:.4f} .pkl"
    with open(tuned_filename, 'wb') as file:
        pickle.dump(grid_search.best_estimator_, file)

    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Grid Search Tuned Model"
    download_button_key = f"download_model_button_{algorithm.replace(' ', '_')}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(tuned_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{tuned_filename}">Download {tuned_filename}</a>', unsafe_allow_html=True)

def perform_clustering_with_random_search(df, selected_features, algorithm, n_iter=10):
    model, param_grid = models_clustering[algorithm]

    # Converting parameter grid to distributions for RandomizedSearchCV
    param_distributions = {}
    for param, values in param_grid.items():
        if isinstance(values[0], int):
            param_distributions[param] = np.random.randint(values[0], values[-1]+1, size=n_iter)
        elif isinstance(values[0], float):
            param_distributions[param] = np.random.uniform(values[0], values[-1], size=n_iter)
        else:
            param_distributions[param] = values

    # Creating RandomizedSearchCV object
    random_search = RandomizedSearchCV(model, param_distributions, n_iter=n_iter, scoring='neg_mean_squared_error', cv=5)

    # Fitting the data to perform random search
    random_search.fit(df[selected_features])

    # Best parameters and best score
    best_params = random_search.best_params_
    best_score = random_search.best_score_

    # Additional evaluation metrics
    labels = random_search.best_estimator_.fit_predict(df[selected_features])
    silhouette = silhouette_score(df[selected_features], labels)
    davies_bouldin = davies_bouldin_score(df[selected_features], labels)
    calinski_harabasz = calinski_harabasz_score(df[selected_features], labels)

    # Displaying metrics
    st.subheader(f"{model} Evaluation Metrics")
    st.write("Best Parameters:", best_params)
    st.write("Silhouette Score:", silhouette)
    st.write("Davies-Bouldin Score:", davies_bouldin)
    st.write("Calinski-Harabasz Score:", calinski_harabasz)
    df['Cluster'] = labels
    fig = px.scatter(df, x=selected_features[0], y=selected_features[1], color='Cluster',
                     title=f"{algorithm} Clustering")
    fig.update_layout(xaxis_title="Features", yaxis_title="Clusters")
    st.plotly_chart(fig)
    random_filename = f"{algorithm.lower().replace(' ', '_')}_clustering_models.pkl"
    with open(random_filename, 'wb') as file:
        pickle.dump(random_search.best_estimator_, file)
    
    st.subheader("Download Model")
    st.write("Click the button below to download the trained model.")

    download_button_label = f"Download {algorithm} Random Search Tuned Model"
    download_button_key = f"download_models_button_{algorithm.replace(' ', '_')}"  # Ensure unique key

    download_button = st.button(download_button_label, key=download_button_key)

    if download_button:
        with open(random_filename, 'rb') as file:
            model_bytes = file.read()
            b64_model = base64.b64encode(model_bytes).decode()
            st.markdown(f'<a href="data:application/octet-stream;base64,{b64_model}" download="{random_filename} random search">Download {random_filename}</a>', unsafe_allow_html=True)
