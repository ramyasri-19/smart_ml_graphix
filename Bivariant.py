import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


def scatter_plot(df, x_column, y_column, container_width=True):
    fig = px.scatter(df, x=x_column, y=y_column)
    st.subheader(f"Scatter Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def box_plot(df, x_column, y_column, container_width=True):
    fig = px.box(df, x=x_column, y=y_column)
    st.subheader(f"Box Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def histogram_plot(df, x_column, color_column, container_width=True):
    fig = px.histogram(df, x=x_column, color=color_column)
    st.subheader(f"Histogram Plot for {x_column} v/s {color_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def hexbin_plot(df, x_column, y_column, container_width=True):
    fig = px.density_heatmap(df, x=x_column, y=y_column, marginal_x="histogram", marginal_y="histogram")
    st.subheader(f"Hexbin Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def violin_plot(df, x_column, y_column, container_width=True):
    fig = px.violin(df, x=x_column, y=y_column)
    st.subheader(f"Violin Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def line_plot(df, x_column, y_column, container_width=True):
    fig = px.line(df, x=x_column, y=y_column)
    st.subheader(f"Line Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def heatmap_plot(df, x_column, y_column, container_width=True):
    fig = px.density_heatmap(df, x=x_column, y=y_column, marginal_x="histogram", marginal_y="histogram")
    st.subheader(f"Heat Map for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def contour_plot(df, x_column, y_column, container_width=True):
    fig = px.density_contour(df, x=x_column, y=y_column)
    st.subheader(f"Counter Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def scatter_plot_with_trendline(df, x_column, y_column, container_width=True):
    fig = px.scatter(df, x=x_column, y=y_column, trendline="ols")
    st.subheader(f"Scatter Plot with Tradeline for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def scatter_plot_matrix(df, container_width=True):
    fig = px.scatter_matrix(df)
    st.plotly_chart(fig, use_container_width=container_width)

def bar_plot(df, x_column, y_column, container_width=True):
    fig = px.bar(df, x=x_column, y=y_column)
    st.subheader(f"Bar Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def strip_plot(df, x_column, y_column, container_width=True):
    fig = px.strip(df, x=x_column, y=y_column)
    st.subheader(f"Strip Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def mosaic_plot(df, x_column, y_column, container_width=True):
    data = df.groupby([x_column, y_column]).size().reset_index(name='count')

    fig = go.Figure(data=go.Heatmap(
        x=data[x_column],
        y=data[y_column],
        z=data['count'],
        colorscale='Viridis',  
        hoverongaps=False
    ))

    fig.update_layout(
        # title=f"Mosaic Plot for {x_column} vs {y_column}",
        xaxis_title=x_column,
        yaxis_title=y_column,
        width=800,  
        height=600,  
        margin=dict(t=50, b=50, l=50, r=50), 
    )
    st.subheader(f"Mosaic Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)


def stacked_area_plot(df, x_column, y_column, container_width=True):
    fig = px.area(df, x=x_column, y=y_column, color=y_column)
    st.subheader(f"Stacked Area Plot for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)

def pie_chart(df, x_column, y_column, container_width=True):
    fig = go.Figure(data=[go.Pie(labels=df[x_column], values=df[y_column])])
    fig.update_layout(title='Pie Chart')
    st.subheader(f"Pie Chart for {x_column} v/s {y_column} for the selected filters")
    st.plotly_chart(fig, use_container_width=container_width)