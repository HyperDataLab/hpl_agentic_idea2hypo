# Sandbox image for model-written experiment code (worker/wrangler.toml, class SandboxContainer).
# No secret is baked in or passed at start, and the class runs without internet. Packages are the
# ones experiment.py may import (docs/stage2-experiments.md); they are installed system-wide before
# USER, since `python -I` ignores user site-packages.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
        numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 scikit-learn==1.5.2 \
    && useradd --create-home --uid 10002 sandbox

WORKDIR /srv
COPY server.py ./server.py
USER sandbox

EXPOSE 8080
CMD ["python", "-I", "/srv/server.py"]
