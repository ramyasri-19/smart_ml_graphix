import streamlit as st
import pandas as pd
import os
from email_validator import validate_email, EmailNotValidError

# Function to validate email using email_validator
def is_valid_email(email):
    try:
        validate_email(email)
        return True
    except EmailNotValidError as e:
        return False

# Function to save data to Excel file
def save_to_excel(name, email, message):
    excel_file = os.path.join(os.getcwd(), "contact_data.xlsx")
    if not os.path.exists(excel_file):
        df = pd.DataFrame(columns=["Name", "Email", "Message"])
    else:
        df = pd.read_excel(excel_file)

    new_data = pd.DataFrame({"Name": [name], "Email": [email], "Message": [message]})
    df = pd.concat([df, new_data], ignore_index=True)
    df.to_excel(excel_file, index=False)

def main():
    st.title("Contact Us")

    name = st.text_input("Name")
    email = st.text_input("Email")
    # Email validation
    if email:
        if is_valid_email(email):
            st.success("Email is valid")
        else:
            st.error("Email is not valid")
    message = st.text_area("Message")
    if st.button("Send"):
        if not name or not email or not message:  # Check if any field is empty
            st.warning("Please fill in all fields!")
        else:
            save_to_excel(name, email, message)
            st.markdown('<style>div[data-baseweb="toast"] div {color: green;}</style>', unsafe_allow_html=True)
            st.toast('Message sent successfully!')

if __name__ == "__main__":
    main()