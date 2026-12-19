# Python
__pycache__/
*.py[cod]
*.pyo

# Virtual environments
venv/
.venv/
env/

# Environment variables and secrets
.env
.env.*
!.env.example

# Jupyter
.ipynb_checkpoints/

# Data files
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep

# Model artifacts
models/*.pkl
models/*.joblib
models/*.h5

# Logs
*.log

# Testing and cache
.pytest_cache/
.mypy_cache/
.coverage
htmlcov/

# Streamlit secrets
.streamlit/secrets.toml

# OS files
.DS_Store
Thumbs.db
