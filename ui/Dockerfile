FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY manage.py /app/manage.py
COPY tib /app/tib
COPY search /app/search

EXPOSE 8000

CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
