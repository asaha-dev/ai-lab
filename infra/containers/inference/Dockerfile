FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN pip install --no-cache-dir transformers==4.48.3
WORKDIR /app
COPY inference.py .
ENTRYPOINT ["python", "/app/inference.py"]
