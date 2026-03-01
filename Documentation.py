import streamlit as st
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns
from IPython.display import HTML
import Documentation as doc

# Load Iris dataset
iris = sns.load_dataset('iris')

def plot_expander(title, description, plot_func, *args, **kwargs):
    st.subheader(title)
    with st.expander(title):
        col1, col2 = st.columns([0.8, 1.2])
        with col1:
            st.write("### " + title + " Description")
            st.write(description)
        with col2:
            st.write("### " + title)
            plot_func(*args, **kwargs)

# Define your plots
def line_plot(data, x, y, title):
    fig = px.line(data, x=x, y=y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def scatter_plot(data, x, y, color, title):
    fig = px.scatter(data, x=x, y=y, color=color, title=title)
    st.plotly_chart(fig, use_container_width=True)

def violin_plot(data, x, y, title):
    fig = px.violin(data, x=x, y=y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def bar_plot(data, x, y, color, title):
    fig = px.bar(data, x=x, y=y, color=color, title=title)
    st.plotly_chart(fig, use_container_width=True)

def box_plot(data, x, y, title):
    fig = px.box(data, x=x, y=y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def area_plot(data, x, y, title):
    fig = px.area(data, x=x, y=y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def funnel_chart(data, x, y, title):
    fig = px.funnel(data, x=x, y=y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def bubble_chart(data, x, y, size, color, title):
    fig = px.scatter(data, x=x, y=y, size=size, color=color, title=title, size_max=50)
    st.plotly_chart(fig, use_container_width=True)

def heat_map(data, title):
    corr = data.corr()
    fig = px.imshow(corr, color_continuous_scale='Inferno', title=title)
    st.plotly_chart(fig, use_container_width=True)

def histograms(data, x, title):
    fig = px.histogram(data, x=x, title=title)
    st.plotly_chart(fig, use_container_width=True)

def pie_chart(data, values, names, title):
    fig = px.pie(data, values=values, names=names, title=title)
    st.plotly_chart(fig, use_container_width=True)

def stacked_bar_chart(data, x, y, color, title):
    fig = px.bar(data, x=x, y=y, color=color, title=title, barmode='stack')
    st.plotly_chart(fig, use_container_width=True)

def tree_map(data, path, values, title):
    fig = px.treemap(data, path=path, values=values, title=title)
    st.plotly_chart(fig, use_container_width=True)

def waterfall_chart(data, x, y, title):
    fig = go.Figure(go.Waterfall(
        name = "20", orientation = "v",
        x = data[x],
        measure = data[y],
        textposition = "outside",
        connector = {"line":{"color":"rgb(63, 63, 63)"}},
    ))
    fig.update_layout(title=title)
    st.plotly_chart(fig, use_container_width=True)

# Define your plots
def step_plot(data, x, y, title):
    fig = px.line(data, x=x, y=y, title=title, line_shape='hv')
    st.plotly_chart(fig, use_container_width=True)

def error_bar_plot(data, x, y, error_y, title):
    fig = px.scatter(data, x=x, y=y, error_y=error_y, title=title)
    st.plotly_chart(fig, use_container_width=True)

def radar_chart(data, categories, title):
    fig = go.Figure()

    for i in range(len(data)):
        fig.add_trace(go.Scatterpolar(
            r=data.iloc[i].values,
            theta=categories,
            fill='toself',
            name=data.index[i]
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True
            )),
        showlegend=True,
        title=title
    )

    st.plotly_chart(fig, use_container_width=True)

def polar_plot(data, theta, r, title):
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=data[r],
        theta=data[theta],
        fill='toself'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True
            )),
        showlegend=False,
        title=title
    )

    st.plotly_chart(fig, use_container_width=True)

def spider_plot(data, title):
    fig = go.Figure()

    for i in range(len(data)):
        fig.add_trace(go.Scatterpolar(
            r=data.iloc[i].values,
            theta=data.columns,
            fill='toself',
            name=data.index[i]
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True
            )),
        showlegend=True,
        title=title
    )

    st.plotly_chart(fig, use_container_width=True)

def scatter3d_plot(data, x, y, z, title):
    fig = go.Figure(data=[go.Scatter3d(
        x=data[x],
        y=data[y],
        z=data[z],
        mode='markers',
        marker=dict(
            size=5,
            color=data[z],                # Color by z value
            colorscale='Viridis',   # choose a colorscale
            opacity=0.8
        )
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x),
            yaxis=dict(title=y),
            zaxis=dict(title=z)
        )
    )

    st.plotly_chart(fig, use_container_width=True)

def surface3d_plot(data, x, y, z, title):
    fig = go.Figure(data=[go.Surface(
        x=data[x],
        y=data[y],
        z=data[z],
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x),
            yaxis=dict(title=y),
            zaxis=dict(title=z)
        )
    )

    st.plotly_chart(fig, use_container_width=True)

def line3d_plot(data, x, y, z, title):
    fig = go.Figure(data=[go.Scatter3d(
        x=data[x],
        y=data[y],
        z=data[z],
        mode='lines',
        line=dict(color='blue', width=2)
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x),
            yaxis=dict(title=y),
            zaxis=dict(title=z)
        )
    )

    st.plotly_chart(fig, use_container_width=True)

def bubble3d_plot(data, x, y, z, title):
    fig = go.Figure(data=[go.Scatter3d(
        x=data[x],
        y=data[y],
        z=data[z],
        mode='markers',
        marker=dict(
            size=data[z],
            color=data[z],
            opacity=0.8,
            colorscale='Viridis'
        )
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x),
            yaxis=dict(title=y),
            zaxis=dict(title=z)
        )
    )

    st.plotly_chart(fig, use_container_width=True)

def mesh3d_plot(data, x, y, z, title):
    fig = go.Figure(data=[go.Mesh3d(
        x=data[x],
        y=data[y],
        z=data[z],
        colorbar_title='z'
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x),
            yaxis=dict(title=y),
            zaxis=dict(title=z)
        )
    )

    st.plotly_chart(fig, use_container_width=True)

def cone_plot(x, y, z, u, v, w, title):
    fig = go.Figure(data=[go.Cone(
        x=x,
        y=y,
        z=z,
        u=u,
        v=v,
        w=w,
        sizemode="absolute",
        sizeref=40,
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title="X"),
            yaxis=dict(title="Y"),
            zaxis=dict(title="Z"),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

def streamtube_plot(x, y, z, u, v, w, title):
    fig = go.Figure(data=[go.Streamtube(
        x=x,
        y=y,
        z=z,
        u=u,
        v=v,
        w=w
    )])

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title="X"),
            yaxis=dict(title="Y"),
            zaxis=dict(title="Z"),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

# Load dataset
housing = fetch_california_housing(as_frame=True)
housing_df = housing.frame

# Function to train and visualize regression model
def regression_analysis(data, x, y, sample_size=100, test_size=0.2, random_state=42):
    """
    Performs linear regression analysis on the provided dataset.

    Parameters:
        data (DataFrame): The dataset containing the features and target variable.
        x (str): The name of the feature to be used as the independent variable.
        y (str): The name of the target variable to be predicted.
        test_size (float, optional): The proportion of the dataset to include in the test split. Defaults to 0.2.
        random_state (int, optional): The seed used by the random number generator. Defaults to 42.
    """
    # Sample a subset of the data for visualization
    data_sample = data.sample(n=sample_size, random_state=random_state)

    # Split the sample data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(data_sample[[x]], data_sample[y], test_size=test_size, random_state=random_state)

    # Train a linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate Mean Squared Error
    mse = mean_squared_error(y_test, y_pred)

    # Visualize the regression line
    fig = px.scatter(x=X_test[x], y=y_test, title=f'{x} vs {y}')
    fig.add_scatter(x=X_test[x], y=model.predict(X_test), mode='lines', name='Regression Line')
    st.plotly_chart(fig, use_container_width=True)

    # Display model performance metrics
    st.write(f"Mean Squared Error: {mse}")
    # Add video documentation
    st.write("### Video Documentation")
    st.write("Learn more about this analysis in the following video:")
    st.video("videos/Regression.webm") 
    
    

def classification_analysis(data, x, y, sample_size=100, test_size=0.2, random_state=42):
    """
    Performs classification analysis on the provided dataset.

    Parameters:
        data (DataFrame): The dataset containing the features and target variable.
        x (str): The name of the feature to be used as the independent variable.
        y (str): The name of the target variable to be predicted.
        test_size (float, optional): The proportion of the dataset to include in the test split. Defaults to 0.2.
        random_state (int, optional): The seed used by the random number generator. Defaults to 42.
    """
    # Sample a subset of the data for visualization
    data_sample = data.sample(n=sample_size, random_state=random_state)

    # Split the sample data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(data_sample[[x]], data_sample[y], test_size=test_size, random_state=random_state)

    # Train a random forest classifier
    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Display classification report
    st.write("Classification Report:")
    st.text(classification_report(y_test, y_pred))  # Display classification report as text

    # You can also display the classification report as markdown for better formatting
    # st.markdown(classification_report(y_test, y_pred))  

    # Additional metrics
    st.write(f"Accuracy: {accuracy}")
    # Add video documentation
    st.write("### Video Documentation")
    st.write("Learn more about this analysis in the following video:")
    st.video("videos/classification.webm") 
    


def clustering_analysis(data, x, y, num_clusters=2, random_state=42):
    """
    Performs clustering analysis on the provided dataset.

    Parameters:
        data (DataFrame): The dataset containing the features.
        x (str): The name of the feature to be used for clustering.
        num_clusters (int, optional): The number of clusters to create. Defaults to 2.
        random_state (int, optional): The seed used by the random number generator. Defaults to 42.
    """
    
    # Perform clustering
    kmeans = KMeans(n_clusters=num_clusters, random_state=random_state)
    clusters = kmeans.fit_predict(data[[x]])

    # Plotting the clusters
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=data[x], y=data[y], hue=clusters, palette='viridis', legend='full')
    plt.title(f'Clustering Analysis: {x} vs {y}')
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend(title='Cluster')
    st.pyplot(plt)

    # Calculate silhouette score
    silhouette_avg = silhouette_score(data[[x]], clusters)
    st.write(f"Silhouette Score: {silhouette_avg}")

def anomaly_analysis(data, x, contamination=0.1, random_state=42):
    """
    Performs anomaly analysis using Isolation Forest on the provided dataset.

    Parameters:
        data (DataFrame): The dataset containing the features.
        x (str): The name of the feature to be used for anomaly detection.
        contamination (float, optional): The proportion of outliers in the dataset. Defaults to 0.1.
        random_state (int, optional): The seed used by the random number generator. Defaults to 42.
    """
    

    # Initialize LabelEncoder
    le = LabelEncoder()

    # Encode the categorical column 'species' into numerical values
    data['encoded_species'] = le.fit_transform(data['species'])

    
    # Encoding categorical feature
    
    # Perform anomaly detection
    isolation_forest = IsolationForest(contamination=contamination, random_state=random_state)
    # Now you can use 'encoded_species' for anomaly detection
    anomalies = isolation_forest.fit_predict(data[['encoded_species']])


    # Plotting the anomalies
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=data[x], y=data.index, hue=anomalies, palette='viridis', legend='full')
    plt.title(f'Anomaly Analysis: {x}')
    plt.xlabel(x)
    plt.ylabel('Index')
    plt.legend(title='Anomaly')
    st.pyplot(plt)
    
    # Count the number of anomalies
    num_anomalies = (anomalies == -1).sum()
    st.write(f"Number of outliers detected: {num_anomalies}")
    # Add video documentation
    st.write("### Video Documentation")
    st.write("Learn more about this analysis in the following video:")
    st.video("videos/Anomaly Detection.webm")

