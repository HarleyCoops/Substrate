FROM python:3.12-slim
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 && \
    pip install --no-cache-dir fastapi==0.115.14 uvicorn==0.34.3 safetensors==0.5.3 numpy==2.2.6
RUN useradd -m -u 1000 app
USER app
WORKDIR /home/app
COPY --chown=app . .
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["python","-m","uvicorn","serve:app","--host","0.0.0.0","--port","7860","--no-access-log"]
