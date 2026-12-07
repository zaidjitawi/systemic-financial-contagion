# Reproducible environment. Data are downloaded at run time (not baked into the image).
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev,dashboard,report]"
COPY . .
ENV PYTHONPATH=/app/src
CMD ["python", "-m", "systemic_risk.cli", "--help"]
