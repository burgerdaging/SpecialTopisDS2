import streamlit as st

page = st.navigation(
    [
        st.Page("app_pages/hello.py", title="Hello", icon="👋"),
        st.Page("app_pages/plotting_demo.py", title="Percubaan Plotting", icon="📈"),
        st.Page("app_pages/mapping_demo.py", title="Percubaan Mapping ", icon="🌍"),
        st.Page("app_pages/dataframe_demo.py", title="Percubaan DataFrame ", icon="📊"),
    ]
)
page.run()  