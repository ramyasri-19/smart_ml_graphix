import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.graph_objs as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder


#2D Graphs
def generate_area_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter(x=selected_df.index, y=selected_df[column], fill="tozeroy", mode="lines", name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter(x=selected_df.index, y=encoded_data, fill="tozeroy", mode="lines", name=column)
            data.append(trace)
    # Create a y-axis title based on selected columns
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Area Plot", xaxis=dict(title="Index"), yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_bar_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Bar(x=selected_df.index, y=selected_df[column], name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Bar(x=selected_df.index, y=encoded_data, name=column)
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Bar Plot", xaxis=dict(title="Index"), yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_box_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Box(y=selected_df[column], name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Box(y=encoded_data, name=column)
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Box Plot", yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_bubble_chart(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            # Normalize the data for bubble size
            normalized_size = (selected_df[column] - selected_df[column].min()) / (selected_df[column].max() - selected_df[column].min())
            # Replace NaN values with a default size (e.g., 0.1)
            normalized_size = np.nan_to_num(normalized_size, nan=0.1)
            trace = go.Scatter(
                x=selected_df.index,
                y=selected_df[column],
                mode='markers',
                marker=dict(
                    size=normalized_size * 10,  # Adjust the scaling factor as needed
                    sizemode='diameter',
                    sizeref=0.1,
                    color=selected_df[column],
                    colorscale='Viridis',
                    opacity=0.7
                )
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            # Normalize the data for bubble size
            normalized_size = (encoded_data - encoded_data.min()) / (encoded_data.max() - encoded_data.min())
            # Replace NaN values with a default size (e.g., 0.1)
            normalized_size = np.nan_to_num(normalized_size, nan=0.1)
            trace = go.Scatter(
                x=selected_df.index,
                y=encoded_data,
                mode='markers',
                marker=dict(
                    size=normalized_size * 10,  # Adjust the scaling factor as needed
                    sizemode='diameter',
                    sizeref=0.1,
                    color=encoded_data,
                    colorscale='Viridis',
                    opacity=0.7
                )
            )
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Bubble chart", yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_funnel_chart(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Funnel(
                x=selected_df[column],
                y=selected_df.index,
                name=column
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Funnel(
                x=encoded_data,
                y=selected_df.index,
                name=column
            )
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Funnel Chart", xaxis=dict(title="Value"), yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_heatmap(selected_df, columns):
    df_to_plot = selected_df[columns]
    transformed_data = pd.DataFrame()
    for column in columns:
        if pd.api.types.is_numeric_dtype(df_to_plot[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            transformed_data[column] = df_to_plot[column]
        else:
            le = LabelEncoder()
            transformed_data[column] = le.fit_transform(df_to_plot[column])
    heatmap_data = transformed_data.corr()
    fig = go.Figure(data=go.Heatmap(z=heatmap_data.values, x=heatmap_data.columns, y=heatmap_data.index))
    fig.update_layout(title="Heatmap")
    return fig

def generate_histogram(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Histogram(x=selected_df[column], name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Histogram(x=encoded_data, name=column)
            data.append(trace)
    layout = go.Layout(title="Histogram", xaxis=dict(title="Values"), yaxis=dict(title="Count"))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_line_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter(x=selected_df.index, y=selected_df[column], mode="lines", name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter(x=selected_df.index, y=encoded_data, mode="lines", name=column)
            data.append(trace)
    layout = go.Layout(title="Line Plot", xaxis=dict(title="Index"), yaxis=dict(title="Values"))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_pie_chart(selected_df, columns):
    data = []
    for column in columns:
        values = selected_df[column].value_counts().values
        labels = selected_df[column].value_counts().index
        trace = go.Pie(values=values, labels=labels, name=column)
        data.append(trace)
        layout = go.Layout(title=f"Pie Chart - {column}")
    fig = go.Figure(data=data, layout=layout)
    return fig


def generate_scatter_matrix(selected_df, columns):
    # Encode non-numeric columns for Scatter Matrix
    for column in columns:
        if not pd.api.types.is_numeric_dtype(selected_df[column]):
            le = LabelEncoder()
            selected_df[column] = le.fit_transform(selected_df[column])

    fig = px.scatter_matrix(selected_df, dimensions=columns, title="Scatter Matrix")
    return fig
    
def generate_scatter_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter(x=selected_df[column], y=selected_df[column], mode="markers", name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter(x=encoded_data, y=encoded_data, mode="markers", name=column)
            data.append(trace)
    layout = go.Layout(title="Scatter Plot", xaxis=dict(title="X"), yaxis=dict(title="Y"))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_stacked_bar_chart(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Bar(x=selected_df.index, y=selected_df[column], name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Bar(x=selected_df.index, y=encoded_data, name=column)
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Stacked Bar Chart", xaxis=dict(title="Index"), yaxis=dict(title="Value"))
    # Create a stacked bar chart by setting barmode to 'stack'
    fig = go.Figure(data=data, layout=layout)
    fig.update_layout(barmode='stack')
    return fig

def generate_tree_map(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Treemap(
                labels=selected_df.index,
                parents=[''] * len(selected_df),  # For a basic tree map with a single level
                values=selected_df[column],
                name=column
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Treemap(
                labels=selected_df.index,
                parents=[''] * len(selected_df),  # For a basic tree map with a single level
                values=encoded_data,
                name=column
            )
            data.append(trace)
        layout = go.Layout(title=f"Tree Map - {column}")
        fig = go.Figure(data=data, layout=layout)
        return fig

def generate_violin_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Violin(y=selected_df[column], name=column)
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Violin(y=encoded_data, name=column)
            data.append(trace)
    layout = go.Layout(title="Violin Plot", yaxis=dict(title="Values"))
    fig = go.Figure(data=data, layout=layout)
    return fig

def generate_waterfall_chart(selected_df, columns):
    data = []
    
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Waterfall(
                x=selected_df.index,
                y=selected_df[column],
                text=selected_df[column],
                name=column
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Waterfall(
                x=selected_df.index,
                y=encoded_data,
                text=encoded_data,
                name=column
            )
            data.append(trace)
    yaxis_title = ', '.join(columns)
    layout = go.Layout(title="Waterfall Chart", xaxis=dict(title="Index"), yaxis=dict(title=yaxis_title))
    fig = go.Figure(data=data, layout=layout)
    return fig


# 3D Graph Functions

import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def generate_3d_area_plot(selected_df, columns):
   
    data = []

    # Create a mesh grid for x and y
    x, y = pd.np.meshgrid(selected_df.index, selected_df.index)

    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)

            # Create a 3D surface plot
            surface = go.Surface(
                x=x,
                y=y,
                z=selected_df[column],
                colorscale="Viridis"  # Choose a colorscale
            )

            # Create a 3D scatter plot for data points
            scatter = go.Scatter3d(
                x=x.flatten(),
                y=y.flatten(),
                z=selected_df[column].values,
                mode='markers',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )

            data.append(surface)
            data.append(scatter)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])

            # Create a 3D surface plot
            surface = go.Surface(
                x=x,
                y=y,
                z=encoded_data,
                colorscale="Viridis"  # Choose a colorscale
            )

            # Create a 3D scatter plot for data points
            scatter = go.Scatter3d(
                x=x.flatten(),
                y=y.flatten(),
                z=encoded_data,
                mode='markers',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )

            data.append(surface)
            data.append(scatter)
    fig = go.Figure()
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )

    return fig


import plotly.graph_objs as go
from sklearn.preprocessing import LabelEncoder

def generate_3d_bar_plot(selected_df, columns):
    data = []
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter3d(
                x=selected_df.index,
                y=[column] * len(selected_df),
                z=[0] * len(selected_df),  # Set the initial z-values to 0
                mode='markers',
                marker=dict(
                    color=selected_df[column],  # Use the column values for color
                    size=12,
                    opacity=0.6,
                    showscale=True  # Show color scale
                ),
                name=column,
                text=selected_df.index
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter3d(
                x=selected_df.index,
                y=[column] * len(selected_df),
                z=[0] * len(selected_df),  # Set the initial z-values to 0
                mode='markers',
                marker=dict(
                    color=encoded_data,  # Use encoded data for color
                    size=12,
                    opacity=0.6,
                    showscale=True  # Show color scale
                ),
                name=column,
                text=selected_df.index
            )
            data.append(trace)
    
    yaxis_title = ', '.join(columns)
    layout = go.Layout(
        title="3D Bar Plot",
        scene=dict(
            xaxis=dict(title="Index"),
            yaxis=dict(title=yaxis_title),
            zaxis=dict(title="Value"),
        )
    )
    fig = go.Figure(data=data, layout=layout)
    
    return fig


def generate_3d_box_plot(selected_df, columns):
    if len(columns) >= 3:
        # Convert any non-numeric columns to numeric
        for col in columns:
            if not pd.api.types.is_numeric_dtype(selected_df[col]):
                selected_df[col] = pd.Categorical(selected_df[col]).codes

        fig = go.Figure()

        # Create a 3D box trace to represent the boxes
        box_trace = go.Box(
            x=selected_df[columns[0]],
            y=selected_df[columns[1]],
            z=selected_df[columns[2]],
            marker=dict(
                color=selected_df[columns[2]],  # Color the boxes based on the third column values
                colorscale='Viridis',  # Use 'Viridis' colormap for coloring
                opacity=0.6
            )
        )
        fig.add_trace(box_trace)

        fig.update_layout(title="3D Box Plot", scene=dict(zaxis=dict(title=columns[2])))

        return fig
    else:
        print("3D Box Plot requires at least 3 columns.")


import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def generate_3d_bubble_chart(selected_df, columns):
    data = []

    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            # Normalize the data for bubble size
            normalized_size = (selected_df[column] - selected_df[column].min()) / (selected_df[column].max() - selected_df[column].min())
            # Replace NaN values with a default size (e.g., 0.1)
            normalized_size = normalized_size.fillna(0.1)
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df[column],
                z=normalized_size,
                mode='markers',
                marker=dict(
                    size=normalized_size * 10,  # Adjust the scaling factor as needed
                    sizemode='diameter',
                    sizeref=0.1,
                    color=selected_df[column],
                    colorscale='Viridis',
                    opacity=0.7
                ),
                name=column
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            # Set a default size for non-numeric data
            default_size = 0.1  # Adjust as needed
            trace = go.Scatter3d(
                x=selected_df.index,
                y=encoded_data,
                z=[default_size] * len(encoded_data),  # Use a default size for non-numeric data
                mode='markers',
                marker=dict(
                    size=[default_size * 10] * len(encoded_data),  # Adjust the scaling factor as needed
                    sizemode='diameter',
                    sizeref=0.1,
                    color=encoded_data,
                    colorscale='Viridis',
                    opacity=0.7
                ),
                name=column
            )
            data.append(trace)

    layout = go.Layout(
        title="3D Bubble Chart",
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Bubble Size',
        )
    )
    fig = go.Figure(data=data, layout=layout)
    return fig

import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def generate_3d_contour_plot(selected_df, columns):
    data = []

    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Contour3d(
                x=selected_df.index,
                y=selected_df.index,
                z=selected_df[column],
                contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project=dict(z=True))),
                name=column
            )
            data.append(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Contour3d(
                x=selected_df.index,
                y=selected_df.index,
                z=encoded_data,
                contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project=dict(z=True))),
                name=column
            )
            data.append(trace)

    layout = go.Layout(
        title="3D Contour Plot",
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE',
        )
    )
    fig = go.Figure(data=data, layout=layout)
    return fig


def generate_3d_heatmap(selected_df, columns):
    if len(columns) >= 3:
        fig = go.Figure(data=go.Heatmap(
            z=selected_df[columns[2]].values.reshape(len(selected_df[columns[0]].unique()), len(selected_df[columns[1]].unique())),
            x=selected_df[columns[0]],
            y=selected_df[columns[1]],
            colorscale='Viridis'
        ))
        fig.update_layout(title="3D Heatmap")
        return fig
    else:
        st.write("3D Heatmap requires at least 3 columns.")

def generate_3d_histogram(selected_df, columns):
    if len(columns) >= 3:
        fig = go.Figure(data=[go.Histogram2d(
            x=selected_df[columns[0]],
            y=selected_df[columns[1]],
            z=selected_df[columns[2]],
            colorscale='Viridis'
        )])
        fig.update_layout(title="3D Histogram")
        return fig
    else:
        st.write("3D Histogram requires at least 3 columns.")

def generate_3d_line_plot(selected_df, columns):
    fig = go.Figure()
    
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=selected_df[column],
                mode='lines',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )
            fig.add_trace(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=encoded_data,
                mode='lines',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )
            fig.add_trace(trace)
    
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )
    
    return fig

def generate_3d_mesh_plot(selected_df, columns):
    fig = go.Figure()
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Mesh3d(x=selected_df[column],y=selected_df.index,z=selected_df.index,opacity=0.5,colorscale='Viridis', name=column)
            fig.add_trace(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Mesh3d(x=encoded_data,y=selected_df.index,z=selected_df.index,opacity=0.5,colorscale='Viridis', name=column)
            fig.add_trace(trace)
    
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )
    
    return fig
    


def generate_3d_pie_chart(selected_df, columns):
    if len(columns) >= 3:
        fig = go.Figure(data=[go.Pie(
            labels=selected_df[columns[0]],
            values=selected_df[columns[1]],
            text=selected_df[columns[2]],
            hoverinfo='label+percent+text',
            hole=0.3,
            opacity=0.8
        )])
        fig.update_layout(title="3D Pie Chart")
        return fig
    else:
        st.write("3D Pie Chart requires at least 3 columns.")

import plotly.graph_objs as go
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def generate_3d_ribbon_plot(selected_df, columns):
    fig = go.Figure()
    
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=selected_df[column],
                mode='lines',
                line=dict(width=10),  # Adjust line width and color
                name=column
            )
            fig.add_trace(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=encoded_data,
                mode='lines',
                line=dict(width=10),  # Adjust line width and color
                name=column
            )
            fig.add_trace(trace)
    
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )
    
    return fig


def generate_3d_scatter_plot(selected_df, columns):
    fig = go.Figure()
    
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=selected_df[column],
                mode='markers',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )
            fig.add_trace(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Scatter3d(
                x=selected_df.index,
                y=selected_df.index,
                z=encoded_data,
                mode='markers',
                marker=dict(
                    size=5,  # Adjust marker size as needed
                    opacity=0.7  # Adjust opacity as needed
                ),
                name=column
            )
            fig.add_trace(trace)
    
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )
    
    return fig

def generate_3d_surface_plot(selected_df, columns):
    fig = go.Figure()
    for column in columns:
        if pd.api.types.is_numeric_dtype(selected_df[column]):
            # Handle missing values by replacing with the mean value
            selected_df[column].fillna(selected_df[column].mean(), inplace=True)
            trace = go.Surface(x=selected_df.index, y=selected_df.index, z=selected_df[column].values, opacity=0.5, colorscale='Viridis', name=column)
            fig.add_trace(trace)
        else:
            le = LabelEncoder()
            encoded_data = le.fit_transform(selected_df[column])
            trace = go.Surface(x=selected_df.index, y=selected_df.index, z=encoded_data, opacity=0.5, colorscale='Viridis', name=column)
            fig.add_trace(trace)
    
    # Create a layout with axis titles
    fig.update_layout(
        scene=dict(
            xaxis_title='X AXIS TITLE',
            yaxis_title='Y AXIS TITLE',
            zaxis_title='Z AXIS TITLE'
        ),
        width=700,
        margin=dict(r=20, b=10, l=10, t=10)
    )
    
    return fig
def generate_3d_violin_plot(selected_df, columns):
    if len(columns) >= 3:
        fig = go.Figure(data=go.Mesh3d(
            x=selected_df[columns[0]],
            y=selected_df[columns[1]],
            z=selected_df[columns[2]],
            color='rgb(255,0,0)',
            colorscale='Viridis'
        ))
        fig.update_layout(title="3D Violin Plot")
        return fig
    else:
        st.write("3D Violin Plot requires at least 3 columns.")