FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

ENV HF_HOME=/home/user/app/.cache

COPY --chown=user requirements.txt ./requirements.txt

RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user backend/ ./backend/
COPY --chown=user detectors/ ./detectors/
COPY --chown=user methods/ ./methods/
COPY --chown=user retrieval/ ./retrieval/
COPY --chown=user data/ ./data/
COPY --chown=user utils/ ./utils/
COPY --chown=user ui/ ./ui/

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
