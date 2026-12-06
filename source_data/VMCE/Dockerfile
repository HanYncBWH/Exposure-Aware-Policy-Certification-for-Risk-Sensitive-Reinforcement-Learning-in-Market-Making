FROM python:3.10.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /workspace/Abides-FKMM

COPY requirements/container-lock.txt /tmp/container-lock.txt
RUN python -m pip install --no-cache-dir -r /tmp/container-lock.txt

COPY . .
RUN python -m pip install --no-cache-dir --no-deps -e .

ENTRYPOINT ["python"]
CMD ["-m", "pytest", "-q"]
