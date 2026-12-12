FROM pytorch/pytorch:latest

WORKDIR /app

COPY . .

RUN pip install -r requirements.txt

CMD [ "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000" ]