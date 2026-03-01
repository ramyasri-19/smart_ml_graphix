import pandas as pd

def upload_and_read_data(file):
    if not file:
        return None 
    file_name = file.name
    file_extension = file_name.split(".")[-1].lower()
    if file_extension == "csv":
        df = pd.read_csv(file)
    elif file_extension in ["xlsx", "xls"]:
        df = pd.read_excel(file)
    else:
        print("Unsupported file format")
        return None
    
    return df