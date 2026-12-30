import pandas as pd
import streamlit as st

st.set_page_config(page_title="UAP ML App", layout="wide")

st.title("UAP ML Starter App")
st.write("A quick Streamlit starter for your project.")

# Sidebar controls
st.sidebar.header("Settings")
name = st.sidebar.text_input("Your name", "World")
rows = st.sidebar.slider("Number of rows", 5, 50, 10)

st.subheader(f"Hello, {name}!")

# Sample data & chart
data = pd.DataFrame(
    {"x": range(rows), "y": [i**2 for i in range(rows)]}
)

col1, col2 = st.columns(2)
with col1:
    st.dataframe(data, use_container_width=True)
with col2:
    st.line_chart(data.set_index("x"))

if st.button("Say hi"):
    st.success("Streamlit is up and running!")
