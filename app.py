import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import io
from collections import Counter

st.set_page_config(page_title="Benford Dashboard", layout="wide")
st.title("Benford's Law Dashboard")
st.write("Upload a file, filter the data, and test whether a column of numbers follows Benford's Law.")

@st.cache_data
def load_data(file_bytes, file_name):
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    else:
        return pd.read_excel(io.BytesIO(file_bytes))

def get_first_digits(amounts, num_digits):
    text = amounts.map(lambda x: f"{x:e}".replace(".",""))
    return text.str[0:num_digits]

def benford_analysis(amounts, num_digits):
    first_digits = get_first_digits(amounts, num_digits)
    counted = Counter(first_digits)

    if num_digits == 1:
        digit_list = range(1, 10)
    else:
        digit_list = range(10, 100)

    digits = []
    counts = []
    benford = []
    for d in digit_list:
        digits.append(d)
        counts.append(counted[str(d)])
        benford.append(math.log10(1+1/d))

    total = sum(counts)

    actual = []
    for c in counts:
        actual.append(c / total)

    table = pd.DataFrame({"Digit": digits,
                          "Count": counts,
                          "Actual %": np.array(actual) * 100,
                          "Benford %": np.array(benford) * 100})
    table["Difference"] = table["Actual %"] - table["Benford %"]

    cum_diff = np.cumsum(actual) -np.cumsum(benford)
    ks_stat = np.max(np.abs(cum_diff))
    critical_value = 1.36 / np.sqrt(total)

    return table, ks_stat, critical_value, total

def make_chart(table, label):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(table["Digit"], table["Actual %"], label="Actual")
    ax.plot(table["Digit"], table["Benford %"], color="red", marker="o", label="Benford")
    ax.set_title(label +": Actual vs Benford")
    ax.set_xlabel("Leading digit(s)")
    ax.set_ylabel("Percent of values")
    if len(table) == 9:
        ax.set_xticks(table["Digit"])
    ax.legend()
    return fig


def show_results(amounts, num_digits, label, amount_col):
    table, ks_stat, critical_value, total = benford_analysis(amounts, num_digits)

    fig = make_chart(table, label)
    st.pyplot(fig)

    col1, col2, col3 = st.columns(3)
    col1.metric("KS statistic", round(float(ks_stat), 5))
    col2.metric("Critical value (5%)", round(float(critical_value), 5))
    col3.metric("Values analyzed", f"{total:,}")

    if ks_stat > critical_value:
        conclusion = "The data is statistically DIFFERENT from Benford's Law."
        st.error(conclusion)
    else:
        conclusion = "The data is NOT statistically different from Benford's Law."
        st.success(conclusion)

    st.dataframe(table)

    report = (f"Benford analysis - {label}\n"
              f"Column analyzed: {amount_col}\n"
              f"Values analyzed: {total}\n"
              f"KS statistic: {ks_stat}\n"
              f"Critical value (5%): {critical_value}\n"
              f"Conclusion: {conclusion}\n")

    picture = io.BytesIO()
    fig.savefig(picture, format="png", bbox_inches="tight")
    plt.close(fig)

    st.download_button("Download chart (PNG)", picture.getvalue(),
                       file_name=f"benford_chart_{num_digits}.png", mime="image/png",
                       key=f"png_{num_digits}")
    st.download_button("Download table (CSV)", table.to_csv(index=False),
                       file_name=f"benford_table_{num_digits}.csv", mime="text/csv",
                       key=f"csv_{num_digits}")
    st.download_button("Download results (TXT)", report,
                       file_name=f"benford_results_{num_digits}.txt", mime="text/plain",
                       key=f"txt_{num_digits}")

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is None:
    st.info("Please upload a file to begin.")
    st.stop()

df = load_data(uploaded_file.getvalue(), uploaded_file.name)

st.subheader("Data Preview")
st.write(f"{len(df):,} rows and {len(df.columns)} columns")
st.dataframe(df.head(10))

number_columns = df.select_dtypes(include="number").columns.tolist()
text_columns = df.select_dtypes(exclude="number").columns.tolist()

if len(number_columns) == 0:
    st.error("This file has no number columns to analyze.")
    st.stop()

st.sidebar.header("Choose Column and Filters")
amount_col = st.sidebar.selectbox("Column to analyze (numbers)", number_columns)

filtered_df = df

filter1_col = st.sidebar.selectbox("Filter 1: choose a column", ["(none)"] + text_columns, key="f1")
if filter1_col != "(none)":
    options1 = sorted(df[filter1_col].dropna().astype(str).unique())
    chosen1 = st.sidebar.multiselect("Filter 1: keep these values", options1, key="v1")
    if len(chosen1) > 0:
        filtereed_df = filtered_df[filtered_df[filter1_col].astype(str).isin(chosen1)]

filter2_col = st.sidebar.selectbox("Filter 2: choose a column", ["(none)"] + text_columns, key="f2")
if filter2_col != "(none)":
    options2 = sorted(df[filter2_col].dropna().astype(str).unique())
    chosen2 = st.sidebar.multiselect("Filter 2: keep these values", options2, key="v2")
    if len(chosen2) > 0:
        filtered_df = filtered_df[filtered_df[filter2_col].astype(str).isin(chosen2)]

low = st.sidebar.number_input("Filter 3: minimum amount", value=float(df[amount_col].min()))
high = st.sidebar.number_input("Filter 3: maximum amount", value=float(df[amount_col].max()))
filtered_df = filtered_df[(filtered_df[amount_col] >= low) & (filtered_df[amount_col] <= high)]

st.write(f"Rows after filtering: {len(filtered_df):,} of {len(df):,}")

if len(filtered_df) == 0:
    st.warning("No rows match your filters. Try changing them.")
    st.stop()

st.subheader("Summary Statistics")
summary = filtered_df[amount_col].describe().to_frame()
st.dataframe(summary)
st.download_button("Download summary statistics (CSV)", summary.to_csv(),
                   file_name="summary_statistics.csv", mime="text/csv")

st.subheader("Benford Analysis")
st.caption("Benford tests work best with thousands of values. Negative numbers are converted to positive and zeros are skipped.")

amounts = filtered_df[amount_col].dropna().abs()
amounts = amounts[amounts != 0]

if len(amounts) == 0:
    st.warning("There are no non-zero values to analyze.")
    st.stop()

tab1, tab2 = st.tabs(["First Digit", "First Two Digits"])

with tab1:
    show_results(amounts, 1, "First Digit", amount_col)

with tab2:
    show_results(amounts, 2, "First Two Digits", amount_col)
