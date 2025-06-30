# Explainable AI Project

## 🛠️ Setup

### Requirements

- Python version 3.12 or later

### Using `uv`

#### Installation (if not already installed)

**Using pip** 
```bash
pip install uv
```

**Windows:**
```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### Install Dependencies with uv
```bash
uv sync
```

---

### Using `pip`

#### Create and Activate a Virtual Environment
**E.g., using venv:**
```bash
python -m venv venv

# source ./venv/bin/activate  (posix)
# .\venv\Scripts\Activate.ps1 (windows)
```

#### Install Dependencies
**In a virtual environment:**
```bash
python -m pip install .
```

## Running the Project

**Start JupyterLab in the browser:**
```bash
python -m jupyter lab
```

### Content
Each notebook can be run independently.
- [`exploration.ipynb`](./notebooks/exploration.ipynb) Data analysis
- [`modeling.ipynb`](./notebooks/modeling.ipynb) Model training and evaluation
- [`explanation.ipynb`](./notebooks/explanation.ipynb) Model explanation

[`src/xai_project`](./src/xai_project) contains reused code and utilities.

## 👥 Authors

- **woranov**
- **JanRupnow**

## 🔗 Additional Resources

- [uv Documentation](https://docs.astral.sh/uv/)
