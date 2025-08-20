import gradio as gr
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Generate a large synthetic dataset
np.random.seed(42)
df = pd.DataFrame({
    "Age": np.random.randint(18, 70, 10000),
    "Salary": np.random.randint(20000, 150000, 10000),
    "Experience": np.random.randint(0, 40, 10000),
    "Department": np.random.choice(["HR", "IT", "Finance", "Sales"], 10000)
})

# Function: Display Data Info
def dataset_info():
    shape = df.shape
    head = df.head().to_html()
    summary = df.describe().to_html()
    return f"<b>Shape:</b> {shape}<br><br><b>Head:</b>{head}<br><br><b>Summary:</b>{summary}"

# Function: Histogram
def histogram(column):
    plt.figure(figsize=(6,4))
    sns.histplot(df[column], kde=True, bins=30)
    plt.title(f"Histogram of {column}")
    return plt.gcf()

# Function: Scatterplot
def scatter(x, y):
    plt.figure(figsize=(6,4))
    sns.scatterplot(data=df, x=x, y=y, alpha=0.5)
    plt.title(f"{x} vs {y}")
    return plt.gcf()

# Function: Correlation Heatmap
def heatmap():
    plt.figure(figsize=(6,4))
    corr = df[["Age", "Salary", "Experience"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    return plt.gcf()

# Gradio Interface
with gr.Blocks() as demo:
    gr.Markdown("## 📊 Large Dataset EDA App")
    with gr.Tab("Dataset Info"):
        btn_info = gr.Button("Show Dataset Info")
        output_info = gr.HTML()
        btn_info.click(fn=dataset_info, outputs=output_info)

    with gr.Tab("Histogram"):
        column = gr.Dropdown(["Age", "Salary", "Experience"], label="Select Column")
        hist_output = gr.Plot()
        column.change(fn=histogram, inputs=column, outputs=hist_output)

    with gr.Tab("Scatterplot"):
        x_col = gr.Dropdown(["Age", "Salary", "Experience"], label="X-axis")
        y_col = gr.Dropdown(["Age", "Salary", "Experience"], label="Y-axis")
        scatter_output = gr.Plot()
        btn_scatter = gr.Button("Generate Scatterplot")
        btn_scatter.click(fn=scatter, inputs=[x_col, y_col], outputs=scatter_output)

    with gr.Tab("Heatmap"):
        heat_output = gr.Plot()
        btn_heat = gr.Button("Show Heatmap")
        btn_heat.click(fn=heatmap, outputs=heat_output)

demo.launch()
