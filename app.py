import streamlit as st
from PIL import Image
# Set page configuration
st.set_page_config(  
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
    page_title="SMART ML GRAPHIX"
)

from streamlit_option_menu import option_menu
from streamlit.components.v1 import html as st_html
from mitosheet.streamlit.v1 import spreadsheet
from PIL import ImageDraw
import pandas as pd
import numpy as np
from datetime import datetime
import time 
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OrdinalEncoder, RobustScaler, MaxAbsScaler, QuantileTransformer, PowerTransformer, Normalizer
from scipy.stats import boxcox, yeojohnson
from scipy.stats.mstats import winsorize
import category_encoders as ce
from sklearn.model_selection import train_test_split
import Load_Data as data
import Graphs as visual
import Individual_Graphs as inv
import Univariant as uni
import Bivariant as bi
import Data_Report as report
import Preprocess as pre
import Home as home
import Documentation as doc
import About_us as aboutus
import Contact_Us as contactus
import tqdm
import sweetviz as sv
import ML_Analysis as ma
import ML_Hyperparametertuning as mh
import Anomaly_Detection as an
import Anomaly_Hyperparameter as ah
import tempfile
import base64
from IPython.display import HTML
import Documentation as doc

def save_text_to_file(text):
    with open("Insights.txt", "a") as file:
        file.write(text + "\n")

def main():

    with st.sidebar:
        selected_option = option_menu('Data Insights Nexus',
                            
                            ['Home',
                            'Data Manipulation',
                            'Data Visualization',
                            'Individual Graph Analysis',
                            'Data Report Generation',
                            'Dataset Univariant Analysis',
                            'Dataset Bivariant Analysis',
                            'Machine Learning',
                            'Machine Learning with Manual Hyperparameter Tuning',
                            'Anomaly Detection',
                            'Anomaly Detection with Manual Hyperparameter Tuning',
                            'Documentation',
                            'About Us',
                            'Contact Us'],
                            icons=[""],
                            default_index=0)
        
        st.subheader("Add Insights")
        insights_text = st.text_area("Type your insights here", height=200)
        current_time = datetime.now().strftime("%H:%M - %d/%m/%Y")
        insights_text_with_datetime = f"{current_time}\n{insights_text}\n\n"

        # Button to save insights
        if st.button("Save Insights"):
            save_text_to_file(insights_text_with_datetime)
            st.markdown('<style>div[data-baseweb="toast"] div {color: green;}</style>', unsafe_allow_html=True)
            st.toast('Insights saved successfully!')
            time.sleep(.5)

            
    # Check if Insights.txt file exists, if not create it
    if not os.path.exists("Insights.txt"):
        with open("Insights.txt", "w") as file:
            file.write("Data Insights Nexus: \n\n")
    image = Image.open("Images/smart_ml_graphix_logo.jpg")

    col1, col2 = st.columns([0.1, 0.9])
    with col1:
        st.image(image,width=100)
    html_title = """
    <style>
    .title-test {
        font-weight: bold;
        padding: -5px;
        border-radius: -6px;
        font-size: 50px;
        text-align: left; 
        margin-left: 100px;
    }
    </style>
    <h1 class="title-test">SMART ML GRAPHIX</h1>
    """


    with col2:
        st.markdown(html_title, unsafe_allow_html=True)

    

    if selected_option == "Home":
        st.header("Welcome! Explore our innovative features and unlock new possibilities for success ⬆️")
        st.header("Data Manipulation:")
        with st.expander("Data Manipulation"):
            profile_data = home.get_profile_dataset()
            st.data_editor(
            profile_data,
            column_config=home.column_configuration,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
        )
        st.header("")
        st.header("Data Visualization:")
        with st.expander("Data Visualization"):
            col1, col2 = st.columns(2)
            with col1:
                bi.scatter_plot_with_trendline(profile_data, "age", "status")
            with col2:
                bi.pie_chart(profile_data, "gender", "age")
        
        st.header("")
        st.header("Data Report Generation:")
        with st.expander("Data Report Generation"):
            photo_1 = "Images/report.png"
            st.image(photo_1, use_column_width=True)
        st.header("")
        st.header("Dataset Univariant Analysis:")
        with st.expander("Dataset Univariant Analysis"):
            photo_2 = "Images/Uni.png"
            st.image(photo_2, use_column_width=True)
        st.header("")
        st.header("Dataset Bivariant Analysis:")
        with st.expander("Data Bivariant Analysis:"):
            photo_3 = "Images/Bi.png"
            st.image(photo_3, use_column_width=True)
        st.header("")
        st.header("Dataset ML Analysis:")
        with st.expander("Dataset ML Analysis"):
            photo_4 = "Images/ML.png"
            st.image(photo_4, use_column_width=True)
        st.header("")
        st.header("Dataset Anomaly Analysis:")
        with st.expander("Dataset Anomaly Analysis"):
            photo_4 = "Images/AD.png"
            st.image(photo_4, use_column_width=True)
              
    elif selected_option == "Data Manipulation":      
        st.write("Upload a Dataset to Manipulate the Data and get the Code for the Manipulation of Data.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset:")
                new_dfs, code = spreadsheet(df)
                code = code if code else "# Edit the spreadsheet above to generate code"
                st.code(code)

    elif selected_option == "Data Visualization":
        st.write("Upload a Dataset to Generate Visualizations.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset")
                if st.button("View my Data"):
                    st.write(df)

                if st.button("Data Description"):
                    st.subheader("Dataset Description")
                    st.write(df.describe())

                # Add a slider to select a range of data
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))

                # Display the selected range of data
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("View my Selected Data Range"):
                    st.write(selected_df)

                # Extract column names for selection
                columns = selected_df.columns.tolist()
                selected_columns = st.multiselect("Select columns", columns)

                # Extract available graph options
                graph_options_2d = {
                    "Area Plot": visual.generate_area_plot,
                    "Bar Plot": visual.generate_bar_plot,
                    "Box Plot": visual.generate_box_plot,
                    "Bubble Chart": visual.generate_bubble_chart,
                    "Funnel Chart": visual.generate_funnel_chart,
                    "Heatmap": visual.generate_heatmap,
                    "Histogram": visual.generate_histogram,
                    "Line Plot": visual.generate_line_plot,
                    "Pie Chart": visual.generate_pie_chart,
                    "Scatter Matrix": visual.generate_scatter_matrix,
                    "Scatter Plot": visual.generate_scatter_plot,
                    "Stacked Bar Chart": visual.generate_stacked_bar_chart,
                    "Tree Map": visual.generate_tree_map,
                    "Violin Plot": visual.generate_violin_plot,
                    "Waterfall Chart": visual.generate_waterfall_chart,
                }

                graph_options_3d = {
                    "3D Bubble Chart": visual.generate_3d_bubble_chart,
                    "3D Line Plot": visual.generate_3d_line_plot,
                    "3D Mesh Plot": visual.generate_3d_mesh_plot,
                    "3D Ribbon Plot": visual.generate_3d_ribbon_plot,
                    "3D Scatter Plot": visual.generate_3d_scatter_plot
                }

                selected_graphs_2d = st.multiselect("Select 2D graph(s)", list(graph_options_2d.keys()))
                selected_graphs_3d = st.multiselect("Select 3D graph(s)", list(graph_options_3d.keys()))

                # Generate selected 2D graphs based on user input
                if selected_columns and selected_graphs_2d:
                    for graph in selected_graphs_2d:
                        st.subheader(graph)
                        graph_function = graph_options_2d[graph]
                        fig = graph_function(selected_df, selected_columns)
                        st.plotly_chart(fig)

                # Generate selected pie charts based on user input
                if selected_columns and "Pie Chart" in selected_graphs_2d:
                    for i, column in enumerate(selected_columns):
                        fig = visual.generate_pie_chart(selected_df, [column])
                        if i == 0:  # Skip generating and displaying the first pie chart
                            continue
                        st.plotly_chart(fig)

                # Generate selected Tree Map based on user input
                if selected_columns and "Tree Map" in selected_graphs_2d:
                    for i, column in enumerate(selected_columns):
                        fig = visual.generate_tree_map(selected_df, [column])
                        if i == 0:  # Skip generating and displaying the first pie chart
                            continue
                        st.plotly_chart(fig)
                
                # Generate selected 3D graphs based on user input
                if selected_columns and selected_graphs_3d:
                    for graph in selected_graphs_3d:
                        st.subheader(graph)
                        graph_function = graph_options_3d[graph]
                        fig = graph_function(selected_df, selected_columns)
                        st.plotly_chart(fig)
    elif selected_option == "Data Report Generation":
        st.write("Upload a dataset to generate reports for your Dataset.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            filename = os.path.splitext(uploaded_file.name)[0]
            if df is not None:
                st.subheader("Dataset:")
                st.write(df) 
                st.subheader("Generate your Report")
                tab1, tab2, tab3 =  st.tabs(["Pandas Profiling Report", "Sweetviz Report", "DTale Analysis"])
                with tab1:
                    st.subheader("Pandas Profiling Report")
                    if st.button("Generate Pandas Profiling Report"):
                        st.subheader("Pandas Profiling Report")
                        # Call the function to generate the report
                        profiling_report_content, _ = report.generate_pandas_profiling_report(df, filename=filename) 
                        st.subheader(f"Download {filename}_Pandas Profiling Report")
                        st.markdown(report.get_download_link(profiling_report_content, f"{filename}_profiling_report.html"), unsafe_allow_html=True)

                with tab2:
                    st.subheader("Sweetviz Report")
                    if st.button("Generate Sweetviz Report"):
                        st.subheader("Sweetviz Report")
                        # Call the function to generate the Sweetviz report
                        sweetviz_report = report.generate_sweetviz_report(df)
                        st_html(f'<div style="height:1000px; overflow:auto;">{sweetviz_report}</div>', height=1000, width=800)
                        st.subheader(f"Download {filename}_Sweetviz Report")
                        st.markdown(report.get_download_link(sweetviz_report,  f"{filename}_sweetviz_report.html"), unsafe_allow_html=True)
                        
                with tab3:
                    st.subheader("D-Tale Report")
                    if st.button("Generate D-Tale Report"):
                        st.subheader("D-Tale Report")
                        # Call the function to generate the report
                        d_tale_report_url = report.generate_dtale_report(df)
                        st.write("D-Tale Report URL:", d_tale_report_url)

    
    elif selected_option == "Individual Graph Analysis":
        st.write("Upload a dataset to generate Individual Graph Analysis for your Dataset.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Uploaded Data")
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                df["Index"] = df.index
         
        # Get the file extension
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
                    inv.plot_line_graph(df)
                elif graph_type == "Scatter Plot":
                    inv.plot_scatter_plot(df)
                elif graph_type == "Violin Plot":
                    inv.plot_violin_plot(df)
                elif graph_type == "Bar Plot":
                    inv.plot_bar_plot(df)
                elif graph_type == "Box Plot":
                    inv.plot_box_plot(df)
                elif graph_type == "Area Plot":
                    inv.plot_area_plot(df)
                elif graph_type == "Funnel Chart":
                    inv.plot_funnel_chart(df)
                elif graph_type == "Bubble Chart":
                    inv.plot_bubble_chart(df)
                elif graph_type == "Heat Map":
                    inv.plot_heat_map(df)
                elif graph_type == "Histogram":
                    inv.plot_histogram(df)
                elif graph_type == "Pie Chart":
                    inv.plot_pie_chart(df)
                elif graph_type == "Stacked Bar Chart":
                    inv.plot_stacked_bar_chart(df)
                elif graph_type == "Tree Map":
                    inv.plot_tree_map(df)
                elif graph_type == "Waterfall Chart":
                    inv.plot_waterfall_chart(df)
                elif graph_type == "Step Plot":
                    inv.plot_step_plot(df)
                elif graph_type == "Error Bar Plot":
                    inv.plot_error_bar_plot(df)
                elif graph_type == "Radar Plot":
                    inv.plot_radar_plot(df)
                elif graph_type == "Polar Plot":
                    inv.plot_polar_plot(df)
                elif graph_type == "Spider Plot":
                    inv.plot_spider_plot(df)
                elif graph_type == "Scattered 3D Plot":
                    inv.plot_scattered_3d_plot(df)
                elif graph_type == "Surface Plot 3D":
                    inv.plot_surface_plot_3d(df)
                elif graph_type == "Bubble 3D Plot":
                    inv.plot_bubble_3d_plot(df)
                elif graph_type == "Mesh 3D Plot":
                    inv.plot_mesh_3d_plot(df)
                elif graph_type == "Cone 3D Plot":
                    inv.plot_cone_3d_plot(df)
                elif graph_type == "3D Line Plot":
                    inv.plot_3d_line_plot(df)


    elif selected_option == "Dataset Univariant Analysis":
        st.write("Upload a dataset to generate Univariant Analysis for your Dataset.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset")
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                st.subheader("Data Types for Each Attribute")
                if st.button("Show Data Types"):
                    uni.display_data_types(df)
                st.subheader("Select a Range of data to Analyze")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("Show Selected Data Range"):
                    st.write(selected_df)
                st.header("Analysis with the original Data")
                st.subheader("Generate a pandas Profiling Report")
                with st.expander("Report for Selected Data Range"):
                    if st.button("Generate Pandas Profiling Report"):
                        profiling_report_content = report.generate_pandas_profiling_report(selected_df) 
                st.subheader("Select columns to Analyze")
                selected_columns = st.multiselect("Select Columns", df.columns)
                for column in selected_columns:
                    with st.expander(f"Univariate Analysis for **{column}**"):
                        if selected_df[column].dtype in ['object']:
                            uni.categorical_analysis(selected_df[column])
                        elif 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            uni.numerical_analysis(selected_df[column])
                        elif 'datetime' in str(selected_df[column].dtype):
                            uni.datetime_analysis(selected_df[column])
                        elif 'timedelta' in str(selected_df[column].dtype):
                            uni.timedelta_analysis(selected_df[column])
                        elif selected_df[column].dtype == 'complex':
                            uni.complex_analysis(selected_df[column])
                        elif selected_df[column].dtype == 'bool':
                            uni.bool_analysis(selected_df[column])
                        else:
                            st.write(f"Analysis for {selected_df[column].dtype} is not yet implemented.")
                st.header("Analysis with the Processed Data")
                st.write("### Remove Duplicates")
                # Add checkboxes for removing duplicates by row and by column
                remove_duplicates_by_row = st.checkbox("Remove Duplicates by Row")
                remove_duplicates_by_column = st.checkbox("Remove Duplicates by Column")

                selected_df = pre.remove_duplicates(selected_df, remove_duplicates_by_row, remove_duplicates_by_column)


                # Display the number of samples and features in a table format
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [selected_df.shape[0]],
                    "Number of Features (Columns)": [selected_df.shape[1]]
                })
                st.table(info_table)

                st.subheader("Convert the Column Datatypes")
                with st.expander("Convert Data Types"):
                    for column in selected_df.columns:
                        new_data_type_options = ["None", 'int64', 'float64', 'str', 'bool','datetime64[ns]']
                        if 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            new_data_type_options.remove('datetime64[ns]')
                        if selected_df[column].dtype == object:
                            remove_list_Object = ['int', 'float', 'datetime64[ns]']
                            new_data_type_options = list(filter(lambda x: x not in remove_list_Object, new_data_type_options))                    
                        new_data_type = st.selectbox(
                            f"Choose new data type for {column}:",
                            new_data_type_options
                        )
                        if new_data_type == "None":
                            continue
                        if new_data_type == 'bool':
                            pre.convert_data_types(selected_df, column, 'bool')
                        if new_data_type == 'datetime' in str(selected_df[column].dtype):
                            pre.convert_data_types(selected_df, column, 'datetime64[ns]')
                        else:
                            pre.convert_data_types(selected_df, column, new_data_type)

                # Display data types, missing values, and preprocessing options in a single table
                st.write("### Data Types, Missing Values, and Preprocessing Options")
                with st.expander("Preprocessing Options"):
                    data_info = pd.DataFrame({
                        "Column": selected_df.columns,
                        "Data Type": selected_df.dtypes,
                        "Missing Values": selected_df.isnull().sum(),
                        "Preprocessing Option": ["" for _ in selected_df.columns]
                    })
                with st.expander("Preprocessing Options"):
                    for column in selected_df.columns:
                        data_type = selected_df[column].dtype
                        imputation_methods = []
                        if np.issubdtype(data_type, np.number):
                            imputation_methods = ["Mean", "Median","Random","Regression", "K-Nearest Neighbors","Remove Column","Remove Row","None" ]
                        elif np.issubdtype(data_type, np.datetime64):
                            imputation_methods = [ "Forward-Fill", "Backward-Fill", "Interpolation","Remove Column","Remove Row","None"]
                        elif data_type == "bool":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        elif data_type == "object":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        # Check if there are any missing values in the column
                        if selected_df[column].isnull().sum() == 0:
                            imputation_methods = ["None"]
                        data_info.loc[data_info["Column"] == column, "Preprocessing Option"] = st.selectbox(
                            f"Choose preprocessing option for {column}:",
                            imputation_methods,
                            key=f"{column}_selectbox"
                        )
                st.write(data_info)

                # Preprocess missing values for selected attributes based on user choices
                with st.expander("Preprocessing Options"):
                    for attr in selected_df.columns:
                        preprocessing_option = data_info[data_info["Column"] == attr]["Preprocessing Option"].values[0]
                        if preprocessing_option != "None" and selected_df[attr].isnull().sum() > 0:
                            pre.preprocess_missing_values(selected_df, attr, preprocessing_option)
                if 'datetime64' in selected_df.dtypes.values:
                    st.subheader("Convert your Date columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for Date Columns"):
                        date_columns = selected_df.select_dtypes(include=['datetime64']).columns
                        for date_column in date_columns:
                            transformation_option = st.selectbox(
                                f"Choose transformation option for {date_column}:",
                                ["Year", "Timestamp", "Month", "Day", "Elapsed Time", "Day of the Week", "Day of the Year", "Quarter", "None"]
                            )
                            pre.transform_date_column(selected_df, date_column, transformation_option)
                st.write("### Preprocessed DataFrame")
                st.dataframe(selected_df)
                st.subheader("Download Preprocessed Data")
                # Convert DataFrame to CSV
                csv_data = selected_df.to_csv(index=False)

                # Modify the file name with "Preprocessed_Data_"
                filename_prefix = "Preprocessed_Data_"
                original_filename = uploaded_file.name.split(".")[0]  # Extracting file name without extension
                csv_filename = f"{filename_prefix}{original_filename}.csv"

                # Offer a download button for the CSV file
                st.download_button(
                    label="Download Preprocessed Data as CSV",
                    data=csv_data,
                    file_name=csv_filename,
                    key="download_csv_button"
                )

                st.subheader("Generate a pandas Profiling Report After Preprocessing")
                with st.expander("Report for Selected Data Range"):
                    if st.button("Generate Pandas Profiling Report", key="generate_report_button"):
                        profiling_report_content = report.generate_pandas_profiling_report(selected_df) 
                st.subheader("Select columns to Analyze After Preprocessing")
                selected_columns = st.multiselect("Select Columns", df.columns, key="Select_columns")
                for column in selected_columns:
                    with st.expander(f"Univariate Analysis for **{column}**"):
                        if selected_df[column].dtype in ['object', 'category']:
                            uni.categorical_analysis(selected_df[column])
                        elif 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            uni.numerical_analysis(selected_df[column])
                        elif 'datetime' in str(selected_df[column].dtype):
                            uni.datetime_analysis(selected_df[column])
                        elif 'timedelta' in str(selected_df[column].dtype):
                            uni.timedelta_analysis(selected_df[column])
                        elif selected_df[column].dtype == 'complex':
                            uni.complex_analysis(selected_df[column])
                        elif selected_df[column].dtype == 'bool':
                            uni.bool_analysis(selected_df[column])
                        else:
                            st.write(f"Analysis for {selected_df[column].dtype} is not yet implemented.")
        

    elif selected_option == "Dataset Bivariant Analysis":
        st.write("Upload a dataset to generate Bivariate Analysis for your Dataset.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            
            if df is not None:
                st.subheader("Dataset")
                if st.button("View my Data"):
                    st.write(df)
                st.subheader("Dataset Description")
                if st.button("Data Description"):
                    st.write(df.describe())

                st.subheader("Select Data Range")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                st.subheader("Selected Data Range")
                if st.button("View my Selected Data Range"):
                    st.write(selected_df)
                    
                st.subheader("Select Data Range with Attribute Filters")
                columns = selected_df.columns.tolist() 
                columns.insert(0, "None")
                selected_column = st.selectbox("Select Attribute", columns, key="First select box")
                if selected_column == "None":
                    filtered_df = selected_df
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)
                elif 'int' in str(selected_df[selected_column].dtype) or 'float' in str(selected_df[selected_column].dtype):
                    st.write((selected_df[selected_column].dtype))
                    st.subheader("Filter Data by Numeric Range")
                    min_val, max_val = selected_df[selected_column].min(), selected_df[selected_column].max()
                    selected_range = st.slider("Select range for " + selected_column, min_value=min_val, max_value=max_val, value=(min_val, max_val))
                    filtered_df = selected_df[(selected_df[selected_column] >= selected_range[0]) & (selected_df[selected_column] <= selected_range[1])]
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)
                elif selected_df[selected_column].dtype == 'bool':
                    st.subheader("Filter Data by Boolean")
                    selected_value = st.selectbox("Select value for " + selected_column, [True, False])
                    filtered_df = selected_df[selected_df[selected_column] == selected_value]
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)
                elif 'datetime64[ns]' in str(selected_df[selected_column].dtype) or 'datetime64' in str(selected_df[selected_column].dtype):
                    st.subheader("Filter Data by Year")
                    min_year, max_year = selected_df[selected_column].dt.year.min(), selected_df[selected_column].dt.year.max()
                    selected_year_range = st.slider("Select year range for " + selected_column, min_value=min_year, max_value=max_year, value=(min_year, max_year))
                    filtered_df = selected_df[(selected_df[selected_column].dt.year >= selected_year_range[0]) & (selected_df[selected_column].dt.year <= selected_year_range[1])]
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)
                elif selected_df[selected_column].dtype == 'timedelta64':
                    st.subheader("Filter Data by Time")
                    selected_time = st.time_input("Select time for " + selected_column)
                    filtered_df = selected_df[selected_df[selected_column].dt.time == selected_time]
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)
                elif selected_df[selected_column].dtype in ['object', 'category']:
                    st.write(selected_df[selected_column].dtype)
                    st.subheader("Filter Data by Category")
                    unique_values = selected_df[selected_column].unique()
                    selected_categories = st.multiselect("Select categories for " + selected_column, unique_values)
                    filtered_df = selected_df[selected_df[selected_column].isin(selected_categories)]
                    if st.button("View Filtered Data"):
                        st.write(filtered_df)

                container_width = True
                col1, col2 = st.columns(2)
                with col1:
                    selected_column_1 = st.selectbox("Select Column 1", ["None"] + list(filtered_df.columns), key="Bi_1")
                    dtype_col1 = None
                    if selected_column_1 != "None":
                        dtype_col1 = filtered_df[selected_column_1].dtype
                        st.write(f"Selected column 1 data type: {dtype_col1}")
                with col2:
                    selected_column_2 = st.selectbox("Select Column 2", ["None"] + list(filtered_df.columns), key="Bi_2")
                    dtype_col2 = None 
                    if selected_column_2 != "None":
                        dtype_col2 = filtered_df[selected_column_2].dtype
                        st.write(f"Selected column 2 data type: {dtype_col2}")

                if selected_column_2 != "None" or selected_column_1 != "None" or dtype_col2 is not None and dtype_col1 is not None:
                    if dtype_col2 is not None:
                    # Continuous vs Continuous
                        if ('int' in str(dtype_col1) or 'float' in str(dtype_col1)) and  ('int' in str(dtype_col2) or 'float' in str(dtype_col2)):
                            bi.scatter_plot_with_trendline(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.contour_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.violin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            # bi.scatter_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            # bi.hexbin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            # bi.line_plot(filtered_df, selected_column_1, selected_column_2, container_width
                            # bi.histogram_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            # numeric_columns = filtered_df.select_dtypes(include=['int', 'float']).columns
                            # if len(numeric_columns) >= 2:
                            #     bi.scatter_plot_matrix(filtered_df[numeric_columns], container_width)
                            # else:
                            #     st.write("Not enough numeric columns to create a scatter plot matrix.")

                        # Continuous vs Categorical
                        elif (('int' in str(dtype_col1) or 'float' in str(dtype_col1)) and (dtype_col2 in ['object', 'category'] or 
                                                                                            dtype_col2 == 'bool')) or ((dtype_col1 in ['object', 'category'] or dtype_col1 == 'bool') and 
                                                                                                                    ('int' in str(dtype_col2) or 'float' in str(dtype_col2)) ):
                            bi.box_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.histogram_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.violin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.bar_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.strip_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            # bi.pie_chart(filtered_df, selected_column_2, selected_column_1, container_width)

                        # Categorical vs Categorical
                        elif (dtype_col1 in ['object', 'category'] or dtype_col1 == 'bool') and (dtype_col2 in ['object', 'category'] or dtype_col2 == 'bool'):
                            bi.histogram_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.mosaic_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            # bi.stacked_area_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            #bi.pie_chart(filtered_df, selected_column_1, selected_column_1, container_width)

                        # Continuous vs Date/Time
                        elif (('int' in str(dtype_col1) or 'float' in str(dtype_col1))  and dtype_col2 == 'datetime64[ns]') or (dtype_col1 == 'datetime64[ns]' and('int' in str(dtype_col1) or 'float' in str(dtype_col1))):
                            bi.scatter_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.violin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.box_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                        
                        # Categorical vs Date/Time
                        elif (((dtype_col1 == 'object' or dtype_col1 == 'bool') and dtype_col2 == 'datetime64[ns]') or (dtype_col1 == 'datetime64[ns]' and dtype_col2 == 'object' or dtype_col2 == 'bool')):
                            bi.histogram_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.bar_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.violin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.box_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)

                        # Date/Time vs Date/Time
                        elif dtype_col1 == 'datetime64[ns]' and dtype_col2 == 'datetime64[ns]':
                            bi.scatter_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.histogram_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.bar_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.violin_plot(filtered_df, selected_column_1, selected_column_2, container_width)
                            bi.box_plot(filtered_df, selected_column_2, selected_column_1, container_width)
                            bi.heatmap_plot(filtered_df, selected_column_1, selected_column_2, container_width)

                        else:
                            st.write("Please select other types of variables for comparison.")
                
               
    elif selected_option == "Machine Learning":
        st.write("Upload a dataset to get the Future Forecast with the Tuning of Hyperparameters.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset")
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [df.shape[0]],
                    "Number of Features (Columns)": [df.shape[1]]
                })
                st.table(info_table)
                st.subheader("Data Types for Each Attribute")
                if st.button("Show Data Types"):
                    uni.display_data_types(df)
                st.subheader("Select a Range of data to Forecast")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("Show Selected Data Range"):
                    st.write(selected_df)
                st.write("### Remove Duplicates")
                # Add checkboxes for removing duplicates by row and by column
                remove_duplicates_by_row = st.checkbox("Remove Duplicates by Row")
                remove_duplicates_by_column = st.checkbox("Remove Duplicates by Column")

                selected_df = pre.remove_duplicates(selected_df, remove_duplicates_by_row, remove_duplicates_by_column)
                # Display the number of samples and features in a table format
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [selected_df.shape[0]],
                    "Number of Features (Columns)": [selected_df.shape[1]]
                })
                st.table(info_table)
                st.write("### Statistical Summary of the Attributes")
                st.write(selected_df.describe())
                st.subheader("Convert the Column Datatypes")
                with st.expander("Convert Data Types"):
                    for column in selected_df.columns:
                        new_data_type_options = ["None", 'int64', 'float64', 'str', 'bool','datetime64[ns]']
                        if 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            new_data_type_options.remove('datetime64[ns]')
                        if selected_df[column].dtype == object:
                            remove_list_Object = ['int', 'float', 'datetime64[ns]']
                            new_data_type_options = list(filter(lambda x: x not in remove_list_Object, new_data_type_options))                    
                        new_data_type = st.selectbox(
                            f"Choose new data type for {column}:",
                            new_data_type_options
                        )
                        if new_data_type == "None":
                            continue
                        if new_data_type == 'bool':
                            pre.convert_data_types(selected_df, column, 'bool')
                        if new_data_type == 'datetime' in str(selected_df[column].dtype):
                            pre.convert_data_types(selected_df, column, 'datetime64[ns]')
                        else:
                            pre.convert_data_types(selected_df, column, new_data_type)

                # Display data types, missing values, and preprocessing options in a single table
                st.write("### Data Types, Missing Values, and Preprocessing Options")
                with st.expander("Preprocessing Options"):
                    data_info = pd.DataFrame({
                        "Column": selected_df.columns,
                        "Data Type": selected_df.dtypes,
                        "Missing Values": selected_df.isnull().sum(),
                        "Preprocessing Option": ["" for _ in selected_df.columns]
                    })
                with st.expander("Preprocessing Options"):
                    for column in selected_df.columns:
                        data_type = selected_df[column].dtype
                        imputation_methods = []
                        if np.issubdtype(data_type, np.number):
                            imputation_methods = ["Mean", "Median","Random","Regression", "K-Nearest Neighbors","Remove Column","Remove Row","None" ]
                        elif np.issubdtype(data_type, np.datetime64):
                            imputation_methods = [ "Forward-Fill", "Backward-Fill", "Interpolation","Remove Column","Remove Row","None"]
                        elif data_type == "bool":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        elif data_type == "object":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        # Check if there are any missing values in the column
                        if selected_df[column].isnull().sum() == 0:
                            imputation_methods = ["None"]
                        data_info.loc[data_info["Column"] == column, "Preprocessing Option"] = st.selectbox(
                            f"Choose preprocessing option for {column}:",
                            imputation_methods,
                            key=f"{column}_selectbox"
                        )
                st.write(data_info)

                # Preprocess missing values for selected attributes based on user choices
                with st.expander("Preprocessing Options"):
                    for attr in selected_df.columns:
                        preprocessing_option = data_info[data_info["Column"] == attr]["Preprocessing Option"].values[0]
                        if preprocessing_option != "None" and selected_df[attr].isnull().sum() > 0:
                            pre.preprocess_missing_values(selected_df, attr, preprocessing_option)
                if 'datetime64' in selected_df.dtypes.values:
                    st.subheader("Convert your Date columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for Date Columns"):
                        date_columns = selected_df.select_dtypes(include=['datetime64']).columns
                        for date_column in date_columns:
                            transformation_option = st.selectbox(
                                f"Choose transformation option for {date_column}:",
                                ["Year", "Timestamp", "Month", "Day", "Elapsed Time", "Day of the Week", "Day of the Year", "Quarter", "None"]
                            )
                            pre.transform_date_column(selected_df, date_column, transformation_option)
                if 'object' in selected_df.dtypes.values:
                    st.subheader("Convert your String columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for String Columns"):
                        # Assuming df and st are defined elsewhere in your Streamlit app
                        encoding_options = ["Label Encoding", "One-Hot Encoding", "Ordinal Encoding", "Binary Encoding", "Count Encoding", "Frequency Encoding"]
                        encoding_dict = {}
                    with st.expander("Transformation Options for String Columns"):
                        for column in selected_df.select_dtypes(include=['object']).columns:
                            encoding_option = st.selectbox(
                                f"Choose encoding technique for {column}:",
                                encoding_options
                            )
                            encoding_dict[column] = encoding_option
                        # Perform encoding for all selected columns
                        for column, encoding_option in encoding_dict.items():
                            selected_df = ma.encode_categorical(selected_df, encoding_option)
                st.subheader("Outlier detection and Imputation")
                # perform outlier detection and imputation
                selected_df = ma.remove_outliers(selected_df, st)
                # Display full dataset after imputation
                st.dataframe(selected_df)
                st.subheader("Data Scaling")
                # Assuming df and st are defined elsewhere in your Streamlit app
                scaling_option = st.selectbox("Choose feature scaling technique:", ["Min-Max Scaling", "Standardization", "Robust Scaling", "Max Absolute Scaling", "Log Transformation", "Box-Cox Transformation", "Yeo-Johnson Transformation", "Quantile Transformation", "Power Transformation", "Unit Vector Scaling", "Max-Min Clipping", "Quantization", "Winsorization", "Normalization by Sum", "Rank Scaling","None"])
                # Apply feature scaling
                selected_df = ma.feature_scaling(selected_df.copy(), scaling_option)  # Assign the scaled DataFrame back to df
                # Display the preprocessed DataFrame
                st.write("### Preprocessed DataFrame")
                # Display the DataFrame after feature scaling
                st.dataframe(selected_df)
                # Add a download button for the preprocessed data
                if st.button("Download Preprocessed Data"):
                    # Specify an absolute path for the download location
                    download_path = os.path.join(os.path.expanduser("~"), "Downloads", f"processed_data_{uploaded_file.name}")    
                    # Save the preprocessed data to the specified location
                    selected_df.to_csv(download_path, index=False)
                    st.success(f"Preprocessed data saved to {download_path}")
                st.subheader("Machine Learning Forecast")
                algorithm_option = st.selectbox("Choose a Machine Learning Algorithm Type:",["Regression", "Classification", "Clustering"])

                if algorithm_option in ["Regression", "Classification"]:
                    target_feature = st.multiselect("Select the target column)", selected_df.columns)
                    if not target_feature:
                        st.warning("Please select at least one target column.")
                    # Initialize selected_attributes as an empty list

                    # Add a checkbox to select all attributes
                    select_all_attributes = st.checkbox("Select All Attributes")

                    # Initialize selected features list
                    selected_features = []

                    # Automatically select all attributes if the checkbox is checked
                    if select_all_attributes:
                        selected_features = list(selected_df.columns.drop(target_feature))

                    # Add a multi-select box for attribute selection
                    selected_features = st.multiselect("Select Attributes", list(selected_df.columns.drop(target_feature)), selected_features)

                    # Continue with the rest of the code
                    X = selected_df[selected_features]
                    y = selected_df[target_feature]

                    # Custom train-test split ratio
                    st.write("Customize Train-Test Split:")
                    test_size = st.slider("Select test size (%)", 1, 99, 20)

                    st.write("Model Training:")
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size / 100, random_state=42)


                    # select_all_attributes = []
                    # # Add a checkbox to select all attributes
                    # select_all_attributes = st.checkbox("Select All Attributes")

                    # # Automatically select all attributes if the checkbox is checked
                    # if select_all_attributes:
                    #     selected_features= list(selected_df.columns.drop(target_feature))
                    # # Add a multi-select box for attribute selection
                    #     selected_features = st.multiselect("Select Attributes", list(selected_df.columns.drop(target_feature)), selected_features)
                    #     X = selected_df[selected_features]
                    #     y = selected_df[target_feature]
                    #     # Custom train-test split ratio
                    #     st.write("Customize Train-Test Split:")
                    #     test_size = st.slider("Select test size (%)", 1, 99, 20)
                    #     st.write("Model Training:")
                    #     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size / 100, random_state=42)
                    # else:  # Clustering
                    #     st.write("Customize Train-Test Split:")
                        
                    if algorithm_option == "Regression":
                        regression_algorithms = st.multiselect("Select regression algorithms to perform:", ["Linear Regression", "Lasso Regression", "Ridge Regression", "Decision Tree Regression", "Random Forest Regression", "SVR", "Gradient Boosting Regression", "XGBoost Regression", "CatBoost Regression", "ElasticNet Regression", "Bayesian Ridge Regression", "Huber Regression", "None"])
                        metrics_list = []
                        for algorithm in regression_algorithms:
                            metrics = ma.perform_regression(selected_df, selected_features, target_feature, test_size, algorithm)
                            metrics_list.append(metrics)
                            # Sort metrics_list based on Mean Squared Error (MSE) in decreasing order
                        Hyperparametertuning= st.multiselect("Choose Hyperparameter tuning technique:", ["RandomSearch CV", "GridSearch CV", "Bayesian Optimization"])
                        results = {} 
                        if "GridSearch CV" in Hyperparametertuning:
                            st.subheader("Grid Search Results for Regression Algorithms") 
                            for algorithm in regression_algorithms:
                                results[algorithm] = ma.perform_regression_with_grid_search(X_train, y_train, X_test, y_test, algorithm)
                        elif "RandomSearch CV" in Hyperparametertuning:
                            st.subheader("Random Search Results for Regression Algorithms")
                            for algorithm in regression_algorithms:
                                results[algorithm] = ma.perform_regression_with_random_search(X_train, y_train, X_test, y_test, algorithm)
                        elif "Bayesian Optimization" in Hyperparametertuning:
                            st.subheader("Bayesian Search Results for Regression Algorithms")
                            for algorithm in regression_algorithms:
                                results[algorithm] = ma.perform_regression_with_bayesian_optimization(X_train, y_train, X_test, y_test, algorithm)
                    elif algorithm_option == "Classification":    
                        classification_algorithms = st.multiselect("Select classification algorithms to perform:", [
                            "Decision Tree Classification", "Random Forest Classification", 
                            "Logistic Regression Classification", "SVM Classification", 
                            "KNN Classification", "Naive Bayes Classification", 
                            "XGBoost Classification", "CatBoost Classification", 
                            "Ensemble Classification", "LDA Classification"])
                        classification_metrics = {}
                        for algorithm in classification_algorithms:
                            metrics = ma.perform_classification(selected_df, selected_features, target_feature, test_size, algorithm)
                            classification_metrics[algorithm] = metrics
                            # Assuming df and st are defined elsewhere in your Streamlit app
                            unique_key = f"{algorithm}_hyperparameter_tuning"
                            Hyperparameter_Tuning= st.multiselect("Choose Hyperparameter tuning technique:", ["GridSearch CV", "RandomSearch CV", "Bayesian Optimization"], key=unique_key)
                            if "GridSearch CV" in Hyperparameter_Tuning:
                                st.subheader("Grid Search Results for Classification Algorithms")
                                results = {}
                                # Perform grid search for each classification algorithm
                                for algorithm in classification_algorithms:
                                    results[algorithm]= ma.perform_classification_with_grid_search(X_train, y_train, X_test, y_test, algorithm)
                            elif "RandomSearch CV" in Hyperparameter_Tuning:
                                st.subheader("Random Search Results for Classification Algorithms")
                                results = {}
                                for algorithm in classification_algorithms:
                                    results[algorithm]= ma.perform_classification_with_random_search(X_train, y_train, X_test, y_test, algorithm)
                            elif "Bayesian Optimization" in Hyperparameter_Tuning:
                                st.subheader("Bayesian Search Results for Classification Algorithms")
                                results = {}
                                for algorithm in classification_algorithms:
                                    results[algorithm]= ma.perform_classification_with_bayesian_optimization(X_train, y_train, X_test, y_test, algorithm)
                else:  # Clustering
                    selected_attributes = []
                    # Add a checkbox to select all attributes
                    select_all_attributes = st.checkbox("Select All Attributes")

                    # Automatically select all attributes if the checkbox is checked
                    if select_all_attributes:
                        selected_features = list(selected_df.columns)

                    # Add a multi-select box for attribute selection
                        selected_features = st.multiselect("Select Attributes", list(selected_df.columns), selected_features)                   
                    n_clusters = st.slider("Select number of clusters", 2, 10, 3)
                    test_size = st.slider("Select test size (%)", 1, 99, 20)
                    clustering_algorithms = st.multiselect("Select clustering algorithms to perform:", ["KMeans", "Agglomerative", "DBSCAN", "MeanShift", "Spectral"])
                    clustering_metrics = {}
                    for algorithm in clustering_algorithms:
                        metrics = ma.perform_clustering(selected_df, selected_features, n_clusters, algorithm)
                        clustering_metrics[algorithm] = metrics
                        st.subheader("Select Hyperparameter Tuning Technique for Clustering Algorithms")
                        Hyperparameter_Tunings= st.multiselect("Choose Hyperparameter tuning technique:", ["GridSearch CV", "RandomSearch CV"])
                        results = {}
                        if "GridSearch CV" in Hyperparameter_Tunings:
                            st.subheader("Grid Search Results for Classification Algorithms")
                            results[algorithm]= ma.perform_clustering_with_grid_search(selected_df, selected_features, algorithm)
                        elif "RandomSearch CV" in Hyperparameter_Tunings:
                            st.subheader("Random Search Results for Classification Algorithms")
                            results[algorithm]= ma.perform_clustering_with_random_search(selected_df, selected_features, algorithm, n_iter=10)        
                if selected_df.empty:
                    st.warning("DataFrame is empty. Please load data.")
                    return
    elif selected_option == "Machine Learning with Manual Hyperparameter Tuning":
        st.write("Upload a dataset to get the Future Forecast with the Tuning of Hyperparameters.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset")
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [df.shape[0]],
                    "Number of Features (Columns)": [df.shape[1]]
                })
                st.table(info_table)
                st.subheader("Data Types for Each Attribute")
                if st.button("Show Data Types"):
                    uni.display_data_types(df)
                st.subheader("Select a Range of data to Forecast")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("Show Selected Data Range"):
                    st.write(selected_df)
                st.write("### Remove Duplicates")
                # Add checkboxes for removing duplicates by row and by column
                remove_duplicates_by_row = st.checkbox("Remove Duplicates by Row")
                remove_duplicates_by_column = st.checkbox("Remove Duplicates by Column")

                selected_df = pre.remove_duplicates(selected_df, remove_duplicates_by_row, remove_duplicates_by_column)


                # Display the number of samples and features in a table format
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [selected_df.shape[0]],
                    "Number of Features (Columns)": [selected_df.shape[1]]
                })
                st.table(info_table)
                st.write("### Statistical Summary of the Features")
                st.write(selected_df.describe())
                st.subheader("Convert the Column Datatypes")
                with st.expander("Convert Data Types"):
                    for column in selected_df.columns:
                        new_data_type_options = ["None", 'int64', 'float64', 'str', 'bool','datetime64[ns]']
                        if 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            new_data_type_options.remove('datetime64[ns]')
                        if selected_df[column].dtype == object:
                            remove_list_Object = ['int', 'float', 'datetime64[ns]']
                            new_data_type_options = list(filter(lambda x: x not in remove_list_Object, new_data_type_options))                    
                        new_data_type = st.selectbox(
                            f"Choose new data type for {column}:",
                            new_data_type_options
                        )
                        if new_data_type == "None":
                            continue
                        if new_data_type == 'bool':
                            pre.convert_data_types(selected_df, column, 'bool')
                        if new_data_type == 'datetime' in str(selected_df[column].dtype):
                            pre.convert_data_types(selected_df, column, 'datetime64[ns]')
                        else:
                            pre.convert_data_types(selected_df, column, new_data_type)

                # Display data types, missing values, and preprocessing options in a single table
                st.write("### Data Types, Missing Values, and Preprocessing Options")
                with st.expander("Preprocessing Options"):
                    data_info = pd.DataFrame({
                        "Column": selected_df.columns,
                        "Data Type": selected_df.dtypes,
                        "Missing Values": selected_df.isnull().sum(),
                        "Preprocessing Option": ["" for _ in selected_df.columns]
                    })
                with st.expander("Preprocessing Options"):
                    for column in selected_df.columns:
                        data_type = selected_df[column].dtype
                        imputation_methods = []
                        if np.issubdtype(data_type, np.number):
                            imputation_methods = ["Mean", "Median","Random","Regression", "K-Nearest Neighbors","Remove Column","Remove Row","None" ]
                        elif np.issubdtype(data_type, np.datetime64):
                            imputation_methods = [ "Forward-Fill", "Backward-Fill", "Interpolation","Remove Column","Remove Row","None"]
                        elif data_type == "bool":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        elif data_type == "object":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        # Check if there are any missing values in the column
                        if selected_df[column].isnull().sum() == 0:
                            imputation_methods = ["None"]
                        data_info.loc[data_info["Column"] == column, "Preprocessing Option"] = st.selectbox(
                            f"Choose preprocessing option for {column}:",
                            imputation_methods,
                            key=f"{column}_selectbox"
                        )
                st.write(data_info)

                # Preprocess missing values for selected attributes based on user choices
                with st.expander("Preprocessing Options"):
                    for attr in selected_df.columns:
                        preprocessing_option = data_info[data_info["Column"] == attr]["Preprocessing Option"].values[0]
                        if preprocessing_option != "None" and selected_df[attr].isnull().sum() > 0:
                            pre.preprocess_missing_values(selected_df, attr, preprocessing_option)
                if 'datetime64' in selected_df.dtypes.values:
                    st.subheader("Convert your Date columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for Date Columns"):
                        date_columns = selected_df.select_dtypes(include=['datetime64']).columns
                        for date_column in date_columns:
                            transformation_option = st.selectbox(
                                f"Choose transformation option for {date_column}:",
                                ["Year", "Timestamp", "Month", "Day", "Elapsed Time", "Day of the Week", "Day of the Year", "Quarter", "None"]
                            )
                            pre.transform_date_column(selected_df, date_column, transformation_option)
                if 'object' in selected_df.dtypes.values:
                    st.subheader("Convert your String columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for String Columns"):
                        # Assuming df and st are defined elsewhere in your Streamlit app
                        encoding_options = ["Label Encoding", "One-Hot Encoding", "Ordinal Encoding", "Binary Encoding", "Count Encoding", "Frequency Encoding"]
                        encoding_dict = {}
                    with st.expander("Transformation Options for String Columns"):
                        for column in selected_df.select_dtypes(include=['object']).columns:
                            encoding_option = st.selectbox(
                                f"Choose encoding technique for {column}:",
                                encoding_options
                            )
                            encoding_dict[column] = encoding_option
                        # Perform encoding for all selected columns
                        for column, encoding_option in encoding_dict.items():
                            selected_df = ma.encode_categorical(selected_df, encoding_option)
                st.subheader("Outlier detection and Imputation")
                # perform outlier detection and imputation
                selected_df = ma.remove_outliers(selected_df, st)
                # Display full dataset after imputation
                st.dataframe(selected_df)
                # Assuming df and st are defined elsewhere in your Streamlit app
                st.subheader("Data Scaling")
                scaling_option = st.selectbox("Choose feature scaling technique:", ["Min-Max Scaling", "Standardization", "Robust Scaling", "Max Absolute Scaling", "Log Transformation", "Box-Cox Transformation", "Yeo-Johnson Transformation", "Quantile Transformation", "Power Transformation", "Unit Vector Scaling", "Max-Min Clipping", "Quantization", "Winsorization", "Normalization by Sum", "Rank Scaling","None"])
                # Apply feature scaling
                selected_df = ma.feature_scaling(selected_df.copy(), scaling_option)  # Assign the scaled DataFrame back to df
                # Display the preprocessed DataFrame
                st.write("### Preprocessed DataFrame")
                # Display the DataFrame after feature scaling
                st.dataframe(selected_df)
                # Add a download button for the preprocessed data
                if st.button("Download Preprocessed Data"):
                    # Specify an absolute path for the download location
                    download_path = os.path.join(os.path.expanduser("~"), "Downloads", f"processed_data_{uploaded_file.name}")    
                    # Save the preprocessed data to the specified location
                    selected_df.to_csv(download_path, index=False)
                    st.success(f"Preprocessed data saved to {download_path}")
                st.subheader("Machine Learning Forecast with Manual Hyperparameters")
                algorithm_option = st.selectbox("Choose a machine learning algorithm:",["Regression", "Classification", "Clustering"])
                if algorithm_option in ["Regression", "Classification"]:
                    # Assume target_feature is the target variable selected by the user
                    target_feature = st.selectbox("Select the target column(s)", selected_df.columns)
                    data_type = selected_df[target_feature].dtype
                    st.write("Data type of the target feature:", data_type)
                    if not target_feature:
                        st.warning("Please select at least one target column.")

                    selected_features = []
                    # Add a checkbox to select all attributes
                    select_all_attributes = st.checkbox("Select All Attributes")
                    # Automatically select all attributes if the checkbox is checked
                    if select_all_attributes:
                        selected_features = list(selected_df.columns.drop(target_feature))
                    # Add a multi-select box for attribute selection
                    selected_features = st.multiselect("Select Attributes", list(selected_df.columns.drop(target_feature)), selected_features)
                    X = selected_df[selected_features]
                else:  # Clustering
                    # Add a checkbox to select all attributes
                    selected_features = []
                    select_all_attributes = st.checkbox("Select All Attributes")
                    # Automatically select all attributes if the checkbox is checked
                    if select_all_attributes:
                        selected_features = list(selected_df.columns)
                    # Add a multi-select box for attribute selection
                    selected_features = st.multiselect("Select Attributes", list(selected_df.columns), selected_features)
                    if selected_df.empty:
                        st.warning("DataFrame is empty. Please load data.")
                        return
                if algorithm_option in ["Regression", "Classification"]:
                    y = selected_df[target_feature]
                    # Custom train-test split ratio
                    st.write("Customize Train-Test Split:")
                    test_size = st.slider("Select test size (%)", 1, 99, 20)
                    st.write("Model Training:")
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size / 100, random_state=42)
                else:  # Clustering
                    st.write("Customize Train-Test Split:")
                if algorithm_option == "Regression":
                    regression_algorithms = st.multiselect("Select regression algorithms to perform:", ["Linear Regression", "Lasso Regression", "Ridge Regression", "Decision Tree Regression", "Random Forest Regression", "Gradient Boosting Regression", "XGBoost Regression", "CatBoost Regression", "ElasticNet Regression", "Huber Regression"])
                    for algorithm in regression_algorithms:
                        if algorithm != "None":
                            mh.perform_regression_with_manual_search(X_train, y_train, X_test, y_test, algorithm)
                elif algorithm_option == "Classification":    
                    classification_algorithms = st.multiselect("Select classification algorithms to perform:", [
                        "Decision Tree Classification", "Random Forest Classification", 
                        "SVM Classification", 
                        "KNN Classification", ])
                    classification_metrics = {}
                    for algorithm in classification_algorithms:
                        if algorithm == "Decision Tree Classification":
                            mh.decision_tree_classification(X_train, y_train, X_test, y_test, algorithm)
                        elif algorithm == "Random Forest Classification":
                            mh.random_forest_classification(X_train, y_train, X_test, y_test,algorithm)
                        elif algorithm == "SVM Classification":
                            mh.svm_classification(X_train, y_train, X_test, y_test, algorithm)
                        elif algorithm =="KNN Classification":
                            mh.knn_classification(X_train, y_train, X_test, y_test,algorithm)
                elif algorithm_option == "Clustering":
                    test_size = st.slider("Select test size (%)", 1, 99, 20)
                    clustering_algorithms = st.multiselect("Select clustering algorithms to perform:", ["KMeans", "Agglomerative", "Spectral"])
                    clustering_metrics = {}
                    for algorithm in clustering_algorithms:
                        if algorithm != "None":
                            mh.perform_clustering_with_manual_search(selected_df, selected_features, algorithm)
                else:
                    st.warning("Please select at least one feature.")

    elif selected_option == "Anomaly Detection":
        st.write("Upload a dataset to Detect Anomalies.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                st.subheader("Dataset")
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [df.shape[0]],
                    "Number of Features (Columns)": [df.shape[1]]
                })
                st.table(info_table)
                st.subheader("Data Types for Each Attribute")
                if st.button("Show Data Types"):
                    uni.display_data_types(df)
                st.subheader("Select a Range of data to Detect Anomalies")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("Show Selected Data Range"):
                    st.write(selected_df)
                st.write("### Remove Duplicates")
                # Add checkboxes for removing duplicates by row and by column
                remove_duplicates_by_row = st.checkbox("Remove Duplicates by Row")
                remove_duplicates_by_column = st.checkbox("Remove Duplicates by Column")

                selected_df = pre.remove_duplicates(selected_df, remove_duplicates_by_row, remove_duplicates_by_column)


                # Display the number of samples and features in a table format
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [selected_df.shape[0]],
                    "Number of Features (Columns)": [selected_df.shape[1]]
                })
                st.table(info_table)
                st.write("### Statistical Summary of the Features")
                st.write(selected_df.describe())
                st.subheader("Convert the Column Datatypes")
                with st.expander("Convert Data Types"):
                    for column in selected_df.columns:
                        new_data_type_options = ["None", 'int64', 'float64', 'str', 'bool','datetime64[ns]']
                        if 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            new_data_type_options.remove('datetime64[ns]')
                        if selected_df[column].dtype == object:
                            remove_list_Object = ['int', 'float', 'datetime64[ns]']
                            new_data_type_options = list(filter(lambda x: x not in remove_list_Object, new_data_type_options))                    
                        new_data_type = st.selectbox(
                            f"Choose new data type for {column}:",
                            new_data_type_options
                        )
                        if new_data_type == "None":
                            continue
                        if new_data_type == 'bool':
                            pre.convert_data_types(selected_df, column, 'bool')
                        if new_data_type == 'datetime' in str(selected_df[column].dtype):
                            pre.convert_data_types(selected_df, column, 'datetime64[ns]')
                        else:
                            pre.convert_data_types(selected_df, column, new_data_type)

                # Display data types, missing values, and preprocessing options in a single table
                st.write("### Data Types, Missing Values, and Preprocessing Options")
                with st.expander("Preprocessing Options"):
                    data_info = pd.DataFrame({
                        "Column": selected_df.columns,
                        "Data Type": selected_df.dtypes,
                        "Missing Values": selected_df.isnull().sum(),
                        "Preprocessing Option": ["" for _ in selected_df.columns]
                    })
                with st.expander("Preprocessing Options"):
                    for column in selected_df.columns:
                        data_type = selected_df[column].dtype
                        imputation_methods = []
                        if np.issubdtype(data_type, np.number):
                            imputation_methods = ["Mean", "Median","Random","Regression", "K-Nearest Neighbors","Remove Column","Remove Row","None" ]
                        elif np.issubdtype(data_type, np.datetime64):
                            imputation_methods = [ "Forward-Fill", "Backward-Fill", "Interpolation","Remove Column","Remove Row","None"]
                        elif data_type == "bool":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        elif data_type == "object":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        # Check if there are any missing values in the column
                        if selected_df[column].isnull().sum() == 0:
                            imputation_methods = ["None"]
                        data_info.loc[data_info["Column"] == column, "Preprocessing Option"] = st.selectbox(
                            f"Choose preprocessing option for {column}:",
                            imputation_methods,
                            key=f"{column}_selectbox"
                        )
                st.write(data_info)

                # Preprocess missing values for selected attributes based on user choices
                with st.expander("Preprocessing Options"):
                    for attr in selected_df.columns:
                        preprocessing_option = data_info[data_info["Column"] == attr]["Preprocessing Option"].values[0]
                        if preprocessing_option != "None" and selected_df[attr].isnull().sum() > 0:
                            pre.preprocess_missing_values(selected_df, attr, preprocessing_option)
                if 'datetime64' in selected_df.dtypes.values:
                    st.subheader("Convert your Date columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for Date Columns"):
                        date_columns = selected_df.select_dtypes(include=['datetime64']).columns
                        for date_column in date_columns:
                            transformation_option = st.selectbox(
                                f"Choose transformation option for {date_column}:",
                                ["Year", "Timestamp", "Month", "Day", "Elapsed Time", "Day of the Week", "Day of the Year", "Quarter", "None"]
                            )
                            pre.transform_date_column(selected_df, date_column, transformation_option)
                if 'object' in selected_df.dtypes.values:
                    st.subheader("Convert your String columns")
                    # Transform date columns into numeric using selected techniques
                    with st.expander("Transformation Options for String Columns"):
                        # Assuming df and st are defined elsewhere in your Streamlit app
                        encoding_options = ["Label Encoding", "One-Hot Encoding", "Ordinal Encoding", "Binary Encoding", "Count Encoding", "Frequency Encoding"]
                        encoding_dict = {}
                    with st.expander("Transformation Options for String Columns"):
                        for column in selected_df.select_dtypes(include=['object']).columns:
                            encoding_option = st.selectbox(
                                f"Choose encoding technique for {column}:",
                                encoding_options
                            )
                            encoding_dict[column] = encoding_option
                        # Perform encoding for all selected columns
                        for column, encoding_option in encoding_dict.items():
                            selected_df = ma.encode_categorical(selected_df, encoding_option)
                st.subheader("Data Scaling")
                # Assuming df and st are defined elsewhere in your Streamlit app
                scaling_option = st.selectbox("Choose feature scaling technique:", ["Min-Max Scaling", "Standardization", "Robust Scaling", "Max Absolute Scaling", "Log Transformation", "Box-Cox Transformation", "Yeo-Johnson Transformation", "Quantile Transformation", "Power Transformation", "Unit Vector Scaling", "Max-Min Clipping", "Quantization", "Winsorization", "Normalization by Sum", "Rank Scaling","None"])
                # Apply feature scaling
                selected_df = ma.feature_scaling(selected_df.copy(), scaling_option)  # Assign the scaled DataFrame back to df
                # Display the preprocessed DataFrame
                st.write("### Preprocessed DataFrame")
                # Display the DataFrame after feature scaling
                st.dataframe(selected_df)
                # Add a download button for the preprocessed data
                if st.button("Download Preprocessed Data"):
                    # Specify an absolute path for the download location
                    download_path = os.path.join(os.path.expanduser("~"), "Downloads", f"processed_data_{uploaded_file.name}")    
                    # Save the preprocessed data to the specified location
                    selected_df.to_csv(download_path, index=False)
                    st.success(f"Preprocessed data saved to {download_path}")
                # Add a slider to select the train and test split
                test_size = st.slider("Select Test Data Percentage", 0, 100, 20, 5)
                
                # Initialize selected_attributes as an empty list
                selected_attributes = []

                # Add a checkbox to select all attributes
                select_all_attributes = st.checkbox("Select All Attributes")

                # Automatically select all attributes if the checkbox is checked
                if select_all_attributes:
                    selected_attributes = list(selected_df.columns)

                # Add a multi-select box for attribute selection
                selected_attributes = st.multiselect("Select Attributes", list(selected_df.columns), selected_attributes)
            # Split the data into train and test based on the selected test size
            # Use the selected attributes for further processing
                train_df = selected_df[selected_attributes].sample(frac=(100 - test_size) / 100, random_state=42)
                test_df = selected_df[selected_attributes].drop(train_df.index)
                anomaly_algorithms = st.multiselect("Select Anomaly algorithms to perform:", ["Isolation Forest", "One-Class SVM", "Local Outlier Factor", "Elliptic Envelope", "K-Means"])            
                for algorithm in anomaly_algorithms:
                    if algorithm == "Isolation Forest":
                        metrics = an.anomaly_detection(selected_df, selected_attributes, test_size, "Isolation Forest")
                        st.subheader("Hyperparameter Tuning Using Grid Search CV")
                        an.anomaly_detection_isolation_forest(selected_df, selected_attributes, test_size)
                    elif algorithm == "One-Class SVM":
                        metrics = an.anomaly_detection(selected_df, selected_attributes, test_size, "One-Class SVM")
                        st.subheader("Hyperparameter Tuning Using Grid Search CV")
                        an.anomaly_detection_one_class_svm(selected_df, selected_attributes, test_size)
                    elif algorithm == "Local Outlier Factor" :
                        metrics = an.anomaly_detection_lof(selected_df, selected_attributes, algorithm)
                        st.subheader("Hyperparameter Tuning Using Grid Search CV")
                        an.anomaly_detection_grid_lof(selected_df, selected_attributes)
                    elif algorithm == "Elliptic Envelope":
                            metrics = an.anomaly_detection(selected_df, selected_attributes, test_size, "Elliptic Envelope")
                            st.subheader("Hyperparameter Tuning Using Grid Search CV")
                            an.anomaly_detection_elliptic_envelope(selected_df, selected_attributes)
                    elif algorithm == "K-Means":
                            metrics = an.anomaly_detection_kmeans(selected_df, selected_attributes, algorithm)
                            st.subheader("Hyperparameter Tuning Using Grid Search CV")
                            an.anomaly_detection_grid_kmeans(selected_df, selected_attributes)


    elif selected_option == "Anomaly Detection with Manual Hyperparameter Tuning":
        st.write("Upload a dataset to Detect Anomalies by Tuning the Hyperparameters.")
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = data.upload_and_read_data(uploaded_file)
            if df is not None:
                if st.button("Show Uploaded Data"):
                    st.dataframe(df)
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [df.shape[0]],
                    "Number of Features (Columns)": [df.shape[1]]
                })
                st.table(info_table)
                st.write("### First Five Records of the Dataset")
                st.write(df.head())
                st.subheader("Data Types for Each column")
                if st.button("Show Data Types"):
                    uni.display_data_types(df)
                st.subheader("Select a Range of data to Forecast")
                data_range = st.slider("Select data range", min_value=0, max_value=len(df)-1, value=(0, len(df)-1))
                st.subheader("Selected Data Range")
                selected_df = df.iloc[data_range[0]:data_range[1]+1]
                if st.button("Show Selected Data Range"):
                    st.write(selected_df)
                st.write("### Remove Duplicates")
                # Add checkboxes for removing duplicates by row and by column
                remove_duplicates_by_row = st.checkbox("Remove Duplicates by Row")
                remove_duplicates_by_column = st.checkbox("Remove Duplicates by Column")

                selected_df = pre.remove_duplicates(selected_df, remove_duplicates_by_row, remove_duplicates_by_column)


                # Display the number of samples and features in a table format
                st.write("### Dataset Information")
                info_table = pd.DataFrame({
                    "Number of Samples (Rows)": [selected_df.shape[0]],
                    "Number of Features (Columns)": [selected_df.shape[1]]
                })
                st.table(info_table)
                st.write("### Statistical Summary of the Features")
                st.write(selected_df.describe())
                st.subheader("Convert the Column Datatypes")
                with st.expander("Convert Data Types"):
                    for column in selected_df.columns:
                        new_data_type_options = ["None", 'int64', 'float64', 'str', 'bool','datetime64[ns]']
                        if 'int' in str(selected_df[column].dtype) or 'float' in str(selected_df[column].dtype):
                            new_data_type_options.remove('datetime64[ns]')
                        if selected_df[column].dtype == object:
                            remove_list_Object = ['int', 'float', 'datetime64[ns]']
                            new_data_type_options = list(filter(lambda x: x not in remove_list_Object, new_data_type_options))                    
                        new_data_type = st.selectbox(
                            f"Choose new data type for {column}:",
                            new_data_type_options
                        )
                        if new_data_type == "None":
                            continue
                        if new_data_type == 'bool':
                            pre.convert_data_types(selected_df, column, 'bool')
                        if new_data_type == 'datetime' in str(selected_df[column].dtype):
                            pre.convert_data_types(selected_df, column, 'datetime64[ns]')
                        else:
                            pre.convert_data_types(selected_df, column, new_data_type)

                # Display data types, missing values, and preprocessing options in a single table
                st.write("### Data Types, Missing Values, and Preprocessing Options")
                with st.expander("Preprocessing Options"):
                    data_info = pd.DataFrame({
                        "Column": selected_df.columns,
                        "Data Type": selected_df.dtypes,
                        "Missing Values": selected_df.isnull().sum(),
                        "Preprocessing Option": ["" for _ in selected_df.columns]
                    })
                with st.expander("Preprocessing Options"):
                    for column in selected_df.columns:
                        data_type = selected_df[column].dtype
                        imputation_methods = []
                        if np.issubdtype(data_type, np.number):
                            imputation_methods = ["Mean", "Median","Random","Regression", "K-Nearest Neighbors","Remove Column","Remove Row","None" ]
                        elif np.issubdtype(data_type, np.datetime64):
                            imputation_methods = [ "Forward-Fill", "Backward-Fill", "Interpolation","Remove Column","Remove Row","None"]
                        elif data_type == "bool":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        elif data_type == "object":
                            imputation_methods = ["Mode", "Random","Remove Column","Remove Row","None"]
                        # Check if there are any missing values in the column
                        if selected_df[column].isnull().sum() == 0:
                            imputation_methods = ["None"]
                        data_info.loc[data_info["Column"] == column, "Preprocessing Option"] = st.selectbox(
                            f"Choose preprocessing option for {column}:",
                            imputation_methods,
                            key=f"{column}_selectbox"
                        )
                st.write(data_info)

                # Preprocess missing values for selected attributes based on user choices
                with st.expander("Preprocessing Options"):
                    for attr in selected_df.columns:
                        preprocessing_option = data_info[data_info["Column"] == attr]["Preprocessing Option"].values[0]
                        if preprocessing_option != "None" and selected_df[attr].isnull().sum() > 0:
                            pre.preprocess_missing_values(selected_df, attr, preprocessing_option)
                
                st.subheader("Convert your Date columns")
                # Transform date columns into numeric using selected techniques
                with st.expander("Transformation Options for Date Columns"):
                    date_columns = selected_df.select_dtypes(include=['datetime64']).columns
                    for date_column in date_columns:
                        transformation_option = st.selectbox(
                            f"Choose transformation option for {date_column}:",
                            ["Year", "Timestamp", "Month", "Day", "Elapsed Time", "Day of the Week", "Day of the Year", "Quarter", "None"]
                        )
                        pre.transform_date_column(selected_df, date_column, transformation_option)
                st.subheader("Convert your String columns")
                # Transform date columns into numeric using selected techniques
                with st.expander("Transformation Options for String Columns"):
                    # Assuming df and st are defined elsewhere in your Streamlit app
                    encoding_options = ["Label Encoding", "One-Hot Encoding", "Ordinal Encoding", "Binary Encoding", "Count Encoding", "Frequency Encoding"]
                    encoding_dict = {}
                with st.expander("Transformation Options for String Columns"):
                    for column in selected_df.select_dtypes(include=['object']).columns:
                        encoding_option = st.selectbox(
                            f"Choose encoding technique for {column}:",
                            encoding_options
                        )
                        encoding_dict[column] = encoding_option
                    # Perform encoding for all selected columns
                    for column, encoding_option in encoding_dict.items():
                        selected_df = ma.encode_categorical(selected_df, encoding_option)
                st.write(selected_df)
                st.subheader("Feature Engineering")
                # Assuming df and st are defined elsewhere in your Streamlit app
                scaling_option = st.selectbox("Choose feature scaling technique:", ["Min-Max Scaling", "Standardization", "Robust Scaling", "Max Absolute Scaling", "Log Transformation", "Box-Cox Transformation", "Yeo-Johnson Transformation", "Quantile Transformation", "Power Transformation", "Unit Vector Scaling", "Max-Min Clipping", "Quantization", "Winsorization", "Normalization by Sum", "Rank Scaling","None"])
                # Apply feature scaling
                selected_df = ma.feature_scaling(selected_df.copy(), scaling_option)  # Assign the scaled DataFrame back to df
                # Display the preprocessed DataFrame
                st.write("### Preprocessed DataFrame")
                # Display the DataFrame after feature scaling
                st.dataframe(selected_df)
                # Add a download button for the preprocessed data
                if st.button("Download Preprocessed Data"):
                    # Specify an absolute path for the download location
                    download_path = os.path.join(os.path.expanduser("~"), "Downloads", f"processed_data_{uploaded_file.name}")    
                    # Save the preprocessed data to the specified location
                    selected_df.to_csv(download_path, index=False)
                    st.success(f"Preprocessed data saved to {download_path}")
                # Add a slider to select the train and test split
                test_size = st.slider("Select Test Data Percentage", 0, 100, 20, 5)
                
                # Initialize selected_attributes as an empty list
                selected_attributes = []

                # Add a checkbox to select all attributes
                select_all_attributes = st.checkbox("Select All Attributes")

                # Automatically select all attributes if the checkbox is checked
                if select_all_attributes:
                    selected_attributes = list(selected_df.columns)

                # Add a multi-select box for attribute selection
                selected_attributes = st.multiselect("Select Attributes", list(selected_df.columns), selected_attributes)
            # Split the data into train and test based on the selected test size
            # Use the selected attributes for further processing
                train_df = selected_df[selected_attributes].sample(frac=(100 - test_size) / 100, random_state=42)
                test_df = selected_df[selected_attributes].drop(train_df.index)
                anomaly_algorithms = st.multiselect("Select Anomaly algorithms to perform:", ["Isolation Forest", "One-Class SVM", "Local Outlier Factor", "Elliptic Envelope", "K-Means"])
                for algorithm in anomaly_algorithms:
                    if algorithm == "Isolation Forest":
                        ah.anomaly_detection_isolation_forest(selected_df, selected_attributes, test_size)
                    elif algorithm == "One-Class SVM":
                        ah.anomaly_detection_one_class_svm(selected_df, selected_attributes, test_size)
                    elif algorithm == "Local Outlier Factor" :
                        ah.anomaly_detection_manual_lof(selected_df, selected_attributes)
                    elif algorithm == "Elliptic Envelope":
                        ah.anomaly_detection_elliptic_envelope(selected_df, selected_attributes)
                    elif algorithm == "K-Means":
                        ah.anomaly_detection_manual_kmeans(selected_df, selected_attributes)
    
    elif selected_option == "Documentation":
        # Add video documentation
        st.write("### Video Documentation")
        st.write("Learn more about this application in the following video:")
        st.video("videos/Smart_ML_Graphix.mp4")
        st.subheader("Considering IRIS Dataset for example:")
        if st.button("Show Data"):
            st.write(doc.iris)
        st.header("Documentation for 2D Graphs")
        doc.plot_expander("Line plot", "Line plots offer a visual representation of data trends over time, facilitating quick identification of patterns and trends. By examining the trajectory of the line, one can infer relationships, fluctuations, and overall trends within the dataset with ease and precision.", doc.line_plot, doc.iris, doc.iris.index, ['sepal_length', 'sepal_width'], "Sepal Length vs Sepal Width")
        doc.plot_expander("Scatter plot", "Scatter plots provide a visual depiction of the relationship between two variables, aiding in the identification of correlations, clusters, or outliers. Through observation of the data points' distribution and dispersion, one can glean insights into the strength and direction of the relationship between the variables being analyzed.", doc.scatter_plot, doc.iris, 'petal_length', 'petal_width', 'species', "Petal Length vs Petal Width")
        doc.plot_expander("Violin plot", "Violin plots offer a comprehensive view of data distribution, displaying both the summary statistics and the probability density of the dataset across different categories or groups. This allows for a nuanced understanding of variability and skewness within the data.", doc.violin_plot, doc.iris, 'species', 'sepal_length', "Distribution of Sepal Length")
        doc.plot_expander("Bar plot", "Bar plots provide a straightforward representation of categorical data, enabling easy comparison of values or frequencies between different categories. The clear visual distinction between bars facilitates quick interpretation and analysis of the dataset.", doc.bar_plot, doc.iris, 'species', 'sepal_length', 'species', "Average Sepal Length by Species")
        doc.plot_expander("Box plot", "Box plots offer a concise summary of the distribution of numerical data, showcasing key statistics such as median, quartiles, and outliers. Their simplicity aids in the identification of central tendencies and variability within the dataset.", doc.box_plot, doc.iris, 'species', 'petal_width', "Distribution of Petal Width by Species")
        doc.plot_expander("Area plot", "Area plots visualize the cumulative contribution of different variables over time or across categories, highlighting trends and patterns in the data. The filled areas beneath the lines enhance the perception of magnitude and proportionality within the dataset.", doc.area_plot, doc.iris, doc.iris.index, 'sepal_length', "Trend of Sepal Length")
        doc.plot_expander("Funnel chart", "Funnel plots are particularly useful for visualizing and comparing rates or proportions across multiple groups or categories. Their distinctive shape enables quick identification of variations in performance or outcomes among different subsets of data.", doc.funnel_chart, doc.iris, 'species', 'sepal_width', "Distribution of Sepal Width")
        doc.plot_expander("Bubble chart", "Bubble plots represent multidimensional data by encoding additional variables through the size and color of the bubbles. This allows for the simultaneous exploration of multiple dimensions within a single visualization, facilitating comprehensive analysis.", doc.bubble_chart, doc.iris, 'sepal_length', 'sepal_width', 'petal_length', 'species', "Sepal Length vs Sepal Width vs Petal Length")
        doc.plot_expander("Heat map", "Heat maps provide a dense visual representation of data by using color gradients to indicate the intensity or magnitude of values within a matrix or grid. They are effective for identifying patterns, clusters, or correlations within large datasets.", doc.heat_map, doc.iris.drop(columns='species'), "Correlation Heatmap")
        doc.plot_expander("Histograms", "Histograms display the frequency distribution of continuous data through the use of bins, offering insights into the shape, central tendency, and variability of the distribution. Their simplicity makes them ideal for exploring the underlying structure of numerical data.", doc.histograms, doc.iris, ['sepal_length', 'sepal_width', 'petal_length'], "Distribution of Iris Features")
        doc.plot_expander("Pie chart", "Pie charts illustrate the proportional composition of a whole by dividing it into slices, each representing a different category or subgroup. While effective for displaying relative proportions, they are best suited for showcasing simple compositions with few categories.", doc.pie_chart, doc.iris, doc.iris['species'].value_counts().values, doc.iris['species'].value_counts().index, "Distribution of Iris Species")
        doc.plot_expander("Stacked bar chart", "Stacked bar charts visually depict the composition of a whole by stacking bars representing different categories on top of each other. This allows for easy comparison of the contribution of each category to the total, enabling insights into relative proportions and trends.", doc.stacked_bar_chart, doc.iris, 'species', 'sepal_length', 'species', "Distribution of Sepal Length by Species")
        doc.plot_expander("Tree map", "Treemaps represent hierarchical data structures through nested rectangles, with each level of the hierarchy represented by a larger rectangle subdivided into smaller ones. They facilitate the visualization of complex relationships and compositions within hierarchical datasets.", doc.tree_map, doc.iris, ['species'], 'sepal_length', "Distribution of Iris Species")
        doc.plot_expander("Waterfall chart", "Waterfall charts provide a clear illustration of the incremental changes contributing to a final value or outcome. Their step-like structure makes it easy to trace the progression from an initial value to a final total, aiding in the analysis of cumulative effects or contributions.", doc.waterfall_chart, doc.iris, 'species', 'petal_length', "Waterfall Chart Example")
        doc.plot_expander("Step plot", "Step plots are essential for visualizing data that changes abruptly, making them ideal for time-series data analysis where changes occur discretely. They provide a clear depiction of trends, facilitating trend identification and comparison between discrete data points.", doc.step_plot, doc.iris, doc.iris.index, ['sepal_length', 'sepal_width'], "Step Plot of Sepal Length and Sepal Width")
        doc.plot_expander("Error bar plot", "Error bar plots are crucial for displaying the variability or uncertainty associated with each data point, aiding in the visualization of statistical measures such as mean, standard deviation, or confidence intervals. They enable researchers to assess the reliability of data, compare groups, and understand the spread of data distribution.", doc.error_bar_plot, doc.iris, 'species', 'petal_length', 'petal_width', "Error Bar Plot of Petal Length and Petal Width")
        doc.plot_expander("Radar chart", "Radar plots, also known as spider or star plots, are valuable for multivariate analysis, allowing simultaneous comparison of multiple variables across different categories. They facilitate the identification of patterns, strengths, and weaknesses in datasets, making them useful for decision-making and performance evaluation.", doc.radar_chart, doc.iris.groupby('species').mean(), doc.iris.columns[:4], "Radar Chart of Iris Features")
        doc.plot_expander("Polar plot", "Polar plots are effective for representing cyclical or directional data, such as wind direction or circular data distributions. They provide a clear visualization of patterns and trends within circular datasets, aiding in the analysis of periodic phenomena and directional relationships.", doc.polar_plot, doc.iris, 'sepal_length', 'sepal_width', "Polar Plot of Sepal Length and Sepal Width")
        doc.plot_expander("Spider plot", "Spider plots, similar to radar plots, are beneficial for comparing multiple variables across different categories. They offer a comprehensive overview of performance or characteristics across various dimensions, making them useful for evaluating and comparing complex datasets in fields such as sports, business, and research.", doc.spider_plot, doc.iris.groupby('species').mean(), "Spider Plot of Iris Features")
        st.header("Documentation for 3D Graphs")
        doc.plot_expander("3D Scatter Plot", "The 3D Scatter Plot provides a comprehensive view of multivariate data, allowing analysts to visually inspect relationships and patterns among variables in three-dimensional space. Its advantages lie in its ability to reveal clusters, outliers, and trends within the dataset. Analysts can infer correlations and spatial distributions of data points, facilitating deeper insights into the underlying structure of the dataset.", doc.scatter3d_plot, doc.iris, 'sepal_length', 'sepal_width', 'petal_length', "3D Scatter Plot of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Line Plot", "The 3D Line Plot visualizes continuous data sequences over three-dimensional coordinates, offering insights into trends, trajectories, and patterns. Its advantages include the clear depiction of temporal and spatial changes, aiding in the analysis of dynamic systems or time-series data. Analysts can infer directional trends, periodic behavior, or irregularities in the dataset from the plotted lines.", doc.line3d_plot, doc.iris, 'sepal_length', 'sepal_width', 'petal_length', "3D Line Plot of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Mesh Plot", "The 3D Mesh Plot represents surfaces defined by a grid of vertices and faces, enabling analysts to visualize complex geometries or mathematical functions in three-dimensional space. Its advantages include precise rendering of intricate surfaces and detailed exploration of spatial relationships. Analysts can infer the shape, curvature, and topology of surfaces, facilitating geometric analysis or modeling tasks.", doc.mesh3d_plot, doc.iris, 'sepal_length', 'sepal_width', 'petal_length', "3D Mesh Plot of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Bubble Chart", "The 3D Bubble Chart displays data points as spheres with varying sizes in three-dimensional space, offering a visually intuitive representation of multivariate data. Its advantages lie in its ability to encode additional information using bubble size, facilitating comparisons and highlighting patterns within the dataset. Analysts can infer relative magnitudes, distributions, and spatial relationships among data points, aiding in exploratory data analysis and pattern recognition.", doc.bubble3d_plot, doc.iris, 'sepal_length', 'sepal_width', 'petal_length', "3D Bubble Chart of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Surface Plot", "The 3D Surface Plot visualizes continuous functions or datasets as smooth, continuous surfaces in three-dimensional space, offering insights into spatial variations and gradients. Its advantages include the clear depiction of complex surfaces and the ability to discern gradients and contours. Analysts can infer the shape, curvature, and spatial distribution of the surface, aiding in mathematical modeling, optimization, or simulation tasks.", doc.surface3d_plot, doc.iris, 'sepal_width', 'sepal_length', 'species', "3D Surface Plot of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Cone Plot", "The 3D Cone Plot represents vector fields by displaying cones at specified coordinates with orientations and magnitudes, facilitating the visualization of flow or directional data in three-dimensional space. Its advantages include the clear depiction of vector directions and magnitudes, aiding in the analysis of fluid dynamics, electromagnetic fields, or mechanical systems. Analysts can infer the flow patterns, divergence, and circulation of the vector field, providing insights into the underlying dynamics.", doc.cone_plot, doc.iris['sepal_length'], doc.iris['sepal_width'], doc.iris['petal_length'], np.zeros(len(doc.iris)), np.zeros(len(doc.iris)), np.ones(len(doc.iris)), "3D Cone Plot of Sepal Length, Sepal Width, and Petal Length")
        doc.plot_expander("3D Streamtube Plot", "The 3D Streamtube Plot visualizes flow fields by rendering streamlines as tubes with varying sizes and colors in three-dimensional space, offering insights into the spatial distribution and behavior of flow phenomena. Its advantages include the clear depiction of flow trajectories and structures, facilitating the analysis of fluid dynamics or transport phenomena. Analysts can infer the flow direction, velocity profile, and turbulence characteristics, aiding in the understanding of complex fluid systems.", doc.streamtube_plot, doc.iris['sepal_length'], doc.iris['sepal_width'], doc.iris['petal_length'], np.zeros(len(doc.iris)), np.zeros(len(doc.iris)), np.ones(len(doc.iris)), "3D Streamtube Plot of Sepal Length, Sepal Width, and Petal Length")
        st.header("Documentation For Machine Learning")
        doc.plot_expander("Regression Analysis","This section performs linear regression analysis on the California Housing dataset. It uses the provided feature as the independent variable (X) and predicts the target variable (Y) using a linear regression model. The mean squared error is calculated to evaluate the model performance.",doc.regression_analysis,doc.housing_df,x='MedInc',y='HouseAge')
        doc.plot_expander("Classification Analysis","This section performs Classification analysis on the Iris dataset. It uses the provided feature as the independent variable (X) and predicts the target variable (Y) using a Random Forest Model. The Accuracy is calculated to evaluate the model performance.",doc.classification_analysis,doc.iris,x='petal_width',y='species')
        doc.plot_expander("Clustering Analysis", "This section performs clustering analysis on the Iris dataset. It uses the provided feature as the independent variable (X) to cluster the data. The KMeans algorithm is employed to create clusters based on the feature provided. The Silhouette Score is calculated to evaluate the quality of the clusters. A scatter plot is generated to visualize the clusters", doc.clustering_analysis, doc.iris, x='petal_width', y='species')
        doc.plot_expander("Anomaly Analysis", "This section performs anomaly analysis on the Iris dataset using Isolation Forest. It detects outliers or anomalies within the data based on the provided feature (X). Isolation Forest algorithm is employed to identify anomalies, where observations that deviate significantly from the norm are considered outliers. The 'contamination' parameter controls the proportion of outliers expected in the dataset. The number of anomalies detected is displayed, along with a scatter plot visualization. Each point in the scatter plot represents an observation in the dataset, with anomalies colored differently from normal observations.  ", doc.anomaly_analysis, doc.iris, x='species')

    elif selected_option == "About Us":
        st.title("About Us:")
        st.write("# Project Supervisor")
        col1, col2, col3= st.columns([1, 0.3, 1])
        with col1:
            st.write("## Dr.P.Nagaraj")
            Nagaraj = "Images/Nagaraj.png"
            image = Image.open(Nagaraj)

            # Create a round mask
            mask = Image.new("L", image.size, 0)
            draw = ImageDraw.Draw(mask)
            draw.ellipse((0, 0, image.size[0], image.size[1]), fill=255)

            # Apply the mask to the image
            rounded_image = Image.composite(image, Image.new("RGBA", image.size, (0, 0, 0, 0)), mask)

            # Display the masked image with only the face region
            st.image(rounded_image, use_column_width=True)
        with col2:
            pass
        with col3:
            st.subheader(" ")
            st.subheader(" ")
            st.subheader(" ")
            st.subheader(" ")
            st.subheader(" ")
            st.subheader(" ")
            st.subheader(" ")
            st.write(f"**Designation :** Assistant Professor ")
            st.write("**Contact Me :**")
            st.markdown('&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'.join([
                aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=P7UIlhbpWzZm&format=png', f'mailto:dastagirireddy8765@gmail.com'),
                aboutus.generate_clickable_icon('https://cdn.worldvectorlogo.com/logos/linkedin-icon-2.svg', "https://www.linkedin.com/in/dastagiri-reddy-tathireddy-292360232/"),
                aboutus.generate_clickable_icon('https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png', " https://github.com/Chinna-8765?tab=repositories"),
                aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/5/51/Facebook_f_logo_%282019%29.svg', "https://www.facebook.com/dastagirireddy.tathireddy"),
                aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png', "https://www.instagram.com/dastagiri__reddy/"),
                aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=I24lanX6Nq71&format=png', f'tel:7780370292'),
            ]), unsafe_allow_html=True)

        st.subheader("")
        st.subheader("")
        st.write("# Team Hustlers")
        col1, col2 = st.columns(2)
        # Display profiles
        for i, person in enumerate(aboutus.person_data):
            if i % 2 == 0:
                with col1:
                    st.write(f"## {person['name']}")
                    image = Image.open(person['photo'])
                    

                    # Create a round mask
                    mask = Image.new("L", image.size, 0)
                    draw = ImageDraw.Draw(mask)
                    draw.ellipse((0, 0, image.size[0], image.size[1]), fill=255)

                    # Apply the mask to the image
                    rounded_image = Image.composite(image, Image.new("RGBA", image.size, (0, 0, 0, 0)), mask)

                    # Display the masked image with only the face region
                    st.image(rounded_image, use_column_width=True)
                    st.write(f"**Designation :** {person['designation']}")
                    st.write("**Contact Me :**")
                    st.markdown('&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'.join([
                        aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=P7UIlhbpWzZm&format=png', f'mailto:{person["email"]}'),
                        aboutus.generate_clickable_icon('https://cdn.worldvectorlogo.com/logos/linkedin-icon-2.svg', person['linkedin']),
                        aboutus.generate_clickable_icon('https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png', person['github']),
                        aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/5/51/Facebook_f_logo_%282019%29.svg', person['facebook']),
                        aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png', person['instagram']),
                        aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=I24lanX6Nq71&format=png', f'tel:{person["mobile_number"]}'),
                    ]), unsafe_allow_html=True)
                    st.write("---")
                
            else:
                with col2:
                    st.write(f"## {person['name']}")
                    image = Image.open(person['photo'])
                    
                    

                    # Create a round mask
                    mask = Image.new("L", image.size, 0)
                    draw = ImageDraw.Draw(mask)
                    draw.ellipse((0, 0, image.size[0], image.size[1]), fill=255)

                    # Apply the mask to the image
                    rounded_image = Image.composite(image, Image.new("RGBA", image.size, (0, 0, 0, 0)), mask)

                    # Display the masked image with only the face region
                    st.image(rounded_image,  use_column_width=True)
                    st.write(f"**Designation :** {person['designation']}")
                    st.write("**Contact Me :**")
                    st.markdown('&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'.join([
                        aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=P7UIlhbpWzZm&format=png', f'mailto:{person["email"]}'),
                        aboutus.generate_clickable_icon('https://cdn.worldvectorlogo.com/logos/linkedin-icon-2.svg', person['linkedin']),
                        aboutus.generate_clickable_icon('https://github.githubassets.com/images/modules/logos_page/GitHub-Mark.png', person['github']),
                        aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/5/51/Facebook_f_logo_%282019%29.svg', person['facebook']),
                        aboutus.generate_clickable_icon('https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png', person['instagram']),
                        aboutus.generate_clickable_icon('https://img.icons8.com/?size=512&id=I24lanX6Nq71&format=png', f'tel:{person["mobile_number"]}'),
                    ]), unsafe_allow_html=True)
                    st.write("---")
    
    elif selected_option == "Contact Us":
        st.title("Contact Us")
        name = st.text_input("Name")
        email = st.text_input("Email")
        # Email validation
        if email:
            if contactus.is_valid_email(email):
                st.success("Email is valid")
            else:
                st.error("Email is not valid")
        message = st.text_area("Message")
        if st.button("Send"):
            if not name or not email or not message:  # Check if any field is empty
                st.warning("Please fill in all fields!")
            else:
                contactus.save_to_excel(name, email, message)
                st.markdown('<style>div[data-baseweb="toast"] div {color: green;}</style>', unsafe_allow_html=True)
                st.toast('Message sent successfully!')

if __name__ == "__main__":
    main()