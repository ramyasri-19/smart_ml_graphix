from ydata_profiling import ProfileReport
from streamlit_pandas_profiling import st_profile_report
import sweetviz as sv
import dtale
import base64
import os
import tempfile
import base64

def generate_pandas_profiling_report(df, filename="Pandas_Profiling_Report"):
    # Generate the profiling report with an empty string as config_file
    profile = ProfileReport(df, title='Pandas Profiling Report', explorative=True, config_file="")
    st_profile_report(profile)
    # Save the report to a temporary HTML file
    temp_file_path = tempfile.NamedTemporaryFile(delete=False, suffix=".html").name
    temp_file_path = os.path.join(tempfile.gettempdir(), f"{filename}_profiling_report.html")
    profile.to_file(temp_file_path)

    # Read the contents of the temporary HTML file
    with open(temp_file_path, "rb") as f:
        report_content = f.read()

    # Remove the temporary HTML file
    os.remove(temp_file_path)
    # Return the profile object
    return report_content, profile

def generate_sweetviz_report(df, filename="Sweetviz_Report"):
    # Generate the Sweetviz report with layout set to vertical
    report = sv.analyze(df)
    # Save the report to a temporary HTML file
    temp_file_path = tempfile.NamedTemporaryFile(delete=False, suffix=".html").name
    report.show_html(filepath=temp_file_path, layout='vertical', open_browser=False)
    
    # Read the HTML content from the temporary file
    with open(temp_file_path, "r") as f:
        html_content = f.read()

    # Remove the temporary HTML file
    os.remove(temp_file_path)

    return html_content


def generate_dtale_report(df):
    # Start D-Tale server and return the URL
    d_tale_instance = dtale.show(df)
    # Get the main URL directly
    return d_tale_instance.main_url()

def get_download_link(content, filename):
    if isinstance(content, str):
        content = content.encode()
    b64 = base64.b64encode(content).decode()
    href = f'<a href="data:file/html;base64,{b64}" download="{filename}">Download {filename}</a>'
    return href