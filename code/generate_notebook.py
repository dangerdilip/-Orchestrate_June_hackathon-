import json
from pathlib import Path

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Multi-Modal Claims Verification — Local VLM Runner\n",
    "This notebook runs the claims verification pipeline using the open-source **Qwen2.5-VL-7B-Instruct** vision model loaded locally on a free GPU (Google Colab free T4, Kaggle free T4x2).\n",
    "\n",
    "Running the model locally avoids daily token quotas and rate limits of proprietary APIs, is completely free, and takes under 3 minutes for the full 44-claim test set."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 1: Install Dependencies\n",
    "This installs the required versions of PyTorch transformers, GPU acceleration engines, and helper packages."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install -q transformers accelerate bitsandbytes qwen-vl-utils pillow pandas"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 2: Extract Uploaded Workspace (Optional)\n",
    "If you uploaded your workspace as a zip file (e.g. `hackerrank-orchestrate-june26-main.zip`), uncomment and run the cell below to extract it."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# !unzip hackerrank-orchestrate-june26-main.zip -d .\n",
    "# %cd hackerrank-orchestrate-june26-main"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 3: Run the Local Pipeline\n",
    "This script downloads the 4-bit quantized Qwen2.5-VL model (approx. 5 GB) directly from Hugging Face and processes the 44 claims in the dataset."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!python code/local_run.py"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 4: Verify the Output CSV\n",
    "Let's check the generated `output.csv` file to confirm that it has exactly 44 claims and the columns are correct."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "df = pd.read_csv(\"output.csv\")\n",
    "print(\"Total Rows processed:\", len(df))\n",
    "print(\"First 5 predictions:\")\n",
    "df.head()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

output_path = Path(__file__).parent / "local_run.ipynb"
output_path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Generated notebook at {output_path}")
