# Use an official lightweight Python runtime
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Install system dependencies (e.g. libgomp1 is required by LightGBM on Debian/Ubuntu)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project codebase
COPY . .

# Expose ports for both the FastAPI backend and Streamlit frontend
EXPOSE 8000
EXPOSE 8501

# Command to run the FastAPI server by default
# (Users can override this command to `streamlit run ...` if they want to run the UI container)
CMD ["uvicorn", "auto_data_scientist.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
