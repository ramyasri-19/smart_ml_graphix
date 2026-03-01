import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Function to plot line graph
def plot_line_graph(df):
    with st.expander("Line Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Line Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="line_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="line_y_column")

            if st.button("Plot Line Graph"):
                fig = px.line(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot scatter plot
def plot_scatter_plot(df):
    with st.expander("Scatter Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Scatter Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="scatter_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="scatter_y_column")

            if st.button("Plot Scatter Plot"):
                fig = px.scatter(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot violin plot
def plot_violin_plot(df):
    with st.expander("Violin Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Violin Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="violin_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="violin_y_column")

            if st.button("Plot Violin Plot"):
                fig = px.violin(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot bar plot
def plot_bar_plot(df):
    with st.expander("Bar Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Bar Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="bar_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="bar_y_column")

            if st.button("Plot Bar Plot"):
                fig = px.bar(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot box plot
def plot_box_plot(df):
    with st.expander("Box Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Box Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="box_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="box_y_column")

            if st.button("Plot Box Plot"):
                fig = px.box(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot area plot
def plot_area_plot(df):
    with st.expander("Area Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Area Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="area_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="area_y_column")

            if st.button("Plot Area Plot"):
                fig = px.area(df, x=x_column, y=y_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot funnel chart
def plot_funnel_chart(df):
    with st.expander("Funnel Chart"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Funnel Chart Options")
            labels_column = st.selectbox("Select Labels Column", options=df.columns, key="funnel_labels_column")
            values_column = st.selectbox("Select Values Column", options=df.columns, key="funnel_values_column")

            if st.button("Plot Funnel Chart"):
                fig = px.funnel(df, x=values_column, y=labels_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot bubble chart
def plot_bubble_chart(df):
    with st.expander("Bubble Chart"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Bubble Chart Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="bubble_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="bubble_y_column")
            size_column = st.selectbox("Select Size Column", options=df.columns, key="bubble_size_column")

        if st.button("Plot Bubble Chart"):
            fig = px.scatter(df, x=x_column, y=y_column, size=size_column)
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Function to plot heat map
def plot_heat_map(df):
    with st.expander("Heat Map"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Heat Map Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="heat_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="heat_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="heat_z_column")

            if st.button("Plot Heat Map"):
                fig = px.imshow(df.pivot_table(index=y_column, columns=x_column, values=z_column))
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot histograms
def plot_histogram(df):
    with st.expander("Histogram"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Histogram Options")
            x_column = st.selectbox("Select Column", options=df.columns, key="hist_x_column")

            if st.button("Plot Histogram"):
                fig = px.histogram(df, x=x_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot pie chart
def plot_pie_chart(df):
    with st.expander("Pie Chart"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Pie Chart Options")
            labels_column = st.selectbox("Select Labels Column", options=df.columns, key="pie_labels_column")
            values_column = st.selectbox("Select Values Column", options=df.columns, key="pie_values_column")

            if st.button("Plot Pie Chart"):
                fig = px.pie(df, names=labels_column, values=values_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot stacked bar chart
def plot_stacked_bar_chart(df):
    with st.expander("Stacked Bar Chart"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Stacked Bar Chart Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="stacked_bar_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="stacked_bar_y_column")
            color_column = st.selectbox("Select Color Column", options=df.columns, key="stacked_bar_color_column")

            if st.button("Plot Stacked Bar Chart"):
                fig = px.bar(df, x=x_column, y=y_column, color=color_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot tree map
def plot_tree_map(df):
    with st.expander("Tree Map"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Tree Map Options")
            labels_column = st.selectbox("Select Labels Column", options=df.columns, key="tree_labels_column")
            values_column = st.selectbox("Select Values Column", options=df.columns, key="tree_values_column")

            if st.button("Plot Tree Map"):
                fig = px.treemap(df, path=[labels_column], values=values_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

def plot_waterfall_chart(df):
    with st.expander("Waterfall Chart"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Waterfall Chart Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="waterfall_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="waterfall_y_column")

            if st.button("Plot Waterfall Chart"):
                fig = go.Figure(go.Waterfall(
                    name = "20", orientation = "v",
                    measure = ["relative", "relative", "total", "relative", "relative", "total"],
                    x = df[x_column],
                    textposition = "outside",
                    text = df[y_column],
                    y = df[y_column]
                ))
                fig.update_layout(title="Waterfall Chart", showlegend=False)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot step plot
def plot_step_plot(df):
    with st.expander("Step Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Step Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="step_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="step_y_column")

            if st.button("Plot Step Plot"):
                fig = px.line(df, x=x_column, y=y_column, line_shape='hv')
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot error bar plot
def plot_error_bar_plot(df):
    with st.expander("Error Bar Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Error Bar Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="error_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="error_y_column")
            error_column = st.selectbox("Select Error Column", options=df.columns, key="error_error_column")

            if st.button("Plot Error Bar Plot"):
                fig = px.scatter(df, x=x_column, y=y_column, error_y=error_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot radar plot
def plot_radar_plot(df):
    with st.expander("Radar Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Radar Plot Options")
            dimensions = st.multiselect("Select Dimensions", options=df.columns, key="radar_dimensions")

            if st.button("Plot Radar Plot"):
                fig = px.line_polar(df, r=dimensions, theta=dimensions)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot polar plot
def plot_polar_plot(df):
    with st.expander("Polar Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Polar Plot Options")
            r_column = st.selectbox("Select R Column", options=df.columns, key="polar_r_column")
            theta_column = st.selectbox("Select Theta Column", options=df.columns, key="polar_theta_column")

            if st.button("Plot Polar Plot"):
                fig = px.scatter_polar(df, r=r_column, theta=theta_column)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot spider plot
def plot_spider_plot(df):
    with st.expander("Spider Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Spider Plot Options")
            dimensions = st.multiselect("Select Dimensions", options=df.columns, key="spider_dimensions")

            if st.button("Plot Spider Plot"):
                fig = px.line_polar(df, r=dimensions, theta=dimensions, line_close=True)
                with col2:
                    st.plotly_chart(fig, use_container_width=True)

# Function to plot scattered 3D plot
def plot_scattered_3d_plot(df):
    with st.expander("Scattered 3D Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Scattered 3D Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="scattered_3d_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="scattered_3d_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="scattered_3d_z_column")

        if st.button("Plot Scattered 3D Plot"):
            fig = px.scatter_3d(df, x=x_column, y=y_column, z=z_column)
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Function to plot surface plot 3D
def plot_surface_plot_3d(df):
    with st.expander("Surface Plot 3D"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Surface Plot 3D Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="surface_3d_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="surface_3d_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="surface_3d_z_column")

        if st.button("Plot Surface Plot 3D"):
            fig = go.Figure(df=[go.Surface(z=df[z_column].values, x=df[x_column].values, y=df[y_column].values)])
            fig.update_layout(scene=dict(
                    xaxis_title=x_column,
                    yaxis_title=y_column,
                    zaxis_title=z_column),
                    title="Surface Plot 3D"
                )
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Function to plot bubble 3D plot
def plot_bubble_3d_plot(df):
    with st.expander("Bubble 3D Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Bubble 3D Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="bubble_3d_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="bubble_3d_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="bubble_3d_z_column")
            size_column = st.selectbox("Select Size Column", options=df.columns, key="bubble_3d_size_column")

        if st.button("Plot Bubble 3D Plot"):
            fig = px.scatter_3d(df, x=x_column, y=y_column, z=z_column, size=size_column)
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Function to plot mesh 3D plot
def plot_mesh_3d_plot(df):
    with st.expander("Mesh 3D Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Mesh 3D Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="mesh_3d_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="mesh_3d_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="mesh_3d_z_column")

        if st.button("Plot Mesh 3D Plot"):
            fig = go.Figure(df=[go.Mesh3d(x=df[x_column], y=df[y_column], z=df[z_column])])
            fig.update_layout(scene=dict(
                    xaxis_title=x_column,
                    yaxis_title=y_column,
                    zaxis_title=z_column),
                    title="Mesh 3D Plot"
                )
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Function to plot cone 3D plot
def plot_cone_3d_plot(df):
    with st.expander("Cone 3D Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Cone 3D Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="cone_3d_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="cone_3d_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="cone_3d_z_column")

        if st.button("Plot Cone 3D Plot"):
            fig = go.Figure(df=[go.Cone(x=df[x_column], y=df[y_column], z=df[z_column],
                                          u=df[x_column], v=df[y_column], w=df[z_column],
                                          sizemode="absolute", sizeref=1, colorscale='Viridis')])
            fig.update_layout(scene=dict(
                    xaxis_title=x_column,
                    yaxis_title=y_column,
                    zaxis_title=z_column),
                    title="Cone 3D Plot"
                )
            with col2:
                st.plotly_chart(fig, use_container_width=True)


# Function to plot 3D line plot
def plot_3d_line_plot(df):
    with st.expander("3D Line Plot"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("3D Line Plot Options")
            x_column = st.selectbox("Select X Column", options=df.columns, key="3d_line_x_column")
            y_column = st.selectbox("Select Y Column", options=df.columns, key="3d_line_y_column")
            z_column = st.selectbox("Select Z Column", options=df.columns, key="3d_line_z_column")

        if st.button("Plot 3D Line Plot"):
            fig = px.line_3d(df, x=x_column, y=y_column, z=z_column)
            with col2:
                st.plotly_chart(fig, use_container_width=True)

# Main function for the Streamlit app
def main():
    st.title("2D and 3D Graph Visualization")

    # File upload
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df["Index"] = df.index

        # Select 2D and 3D graph types
        graph_types = ["Line Plot", "Scatter Plot", "Violin Plot", "Bar Plot", "Box Plot", 
                       "Area Plot", "Funnel Chart", "Bubble Chart", "Heat Map", 
                       "Histogram", "Pie Chart", "Stacked Bar Chart",
                       "Tree Map", "Waterfall Chart", "Step Plot", "Error Bar Plot",
                       "Radar Plot", "Polar Plot", "Spider Plot", "Scattered 3D Plot",
                       "Surface Plot 3D", "Bubble 3D Plot", "Mesh 3D Plot",
                       "Cone 3D Plot", "Streamtube 3D Plot", "3D Line Plot"]
        selected_graphs = st.multiselect("Select 2D and 3D Graph Types", graph_types)

        for graph_type in selected_graphs:
            if graph_type == "Line Plot":
                plot_line_graph(df)
            elif graph_type == "Scatter Plot":
                plot_scatter_plot(df)
            elif graph_type == "Violin Plot":
                plot_violin_plot(df)
            elif graph_type == "Bar Plot":
                plot_bar_plot(df)
            elif graph_type == "Box Plot":
                plot_box_plot(df)
            elif graph_type == "Area Plot":
                plot_area_plot(df)
            elif graph_type == "Funnel Chart":
                plot_funnel_chart(df)
            elif graph_type == "Bubble Chart":
                plot_bubble_chart(df)
            elif graph_type == "Heat Map":
                plot_heat_map(df)
            elif graph_type == "Histogram":
                plot_histogram(df)
            elif graph_type == "Pie Chart":
                plot_pie_chart(df)
            elif graph_type == "Stacked Bar Chart":
                plot_stacked_bar_chart(df)
            elif graph_type == "Tree Map":
                plot_tree_map(df)
            elif graph_type == "Waterfall Chart":
                plot_waterfall_chart(df)
            elif graph_type == "Step Plot":
                plot_step_plot(df)
            elif graph_type == "Error Bar Plot":
                plot_error_bar_plot(df)
            elif graph_type == "Radar Plot":
                plot_radar_plot(df)
            elif graph_type == "Polar Plot":
                plot_polar_plot(df)
            elif graph_type == "Spider Plot":
                plot_spider_plot(df)
            elif graph_type == "Scattered 3D Plot":
                plot_scattered_3d_plot(df)
            elif graph_type == "Surface Plot 3D":
                plot_surface_plot_3d(df)
            elif graph_type == "Bubble 3D Plot":
                plot_bubble_3d_plot(df)
            elif graph_type == "Mesh 3D Plot":
                plot_mesh_3d_plot(df)
            elif graph_type == "Cone 3D Plot":
                plot_cone_3d_plot(df)
            elif graph_type == "3D Line Plot":
                plot_3d_line_plot(df)

# Run the app
if __name__ == "__main__":
    main()
