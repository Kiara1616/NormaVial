FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

RUN useradd -m -u 1000 user

WORKDIR /home/user/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user .streamlit ./.streamlit
COPY --chown=user:user rag ./rag
COPY --chown=user:user data/corpus ./data/corpus
COPY --chown=user:user data/eval ./data/eval
COPY --chown=user:user app.py ./app.py

RUN mkdir -p /home/user/app/data/index && chown -R user:user /home/user/app

USER user

RUN python -m rag.retriever --build

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
