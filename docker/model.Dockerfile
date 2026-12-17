ARG PYTHON_VERSION=3.10

FROM python:${PYTHON_VERSION}-slim

WORKDIR /usr/src/app

COPY requirements.txt .
COPY pyproject.toml .

COPY ./src ./src

RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir .

COPY ./models/ ./models

CMD ["cc-model"]