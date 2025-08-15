# Use Python base optimized for size
FROM python:3.11-slim

# Install system dependencies for PDF generation
RUN apt-get update && apt-get install -y \
    libpangocairo-1.0-0 \
    libcairo2 \
    libgdk-pixbuf2.0-0 \
    libffi-dev \
    libxml2 \
    libxslt1.1 \
    openjdk-17-jre \
    libreoffice-writer \
    libreoffice-impress \
    --no-install-recommends && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /var/task
ENV HOME=/tmp
# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy the application src
COPY  src/ ./src/
COPY  fonts/DejaVuSans.ttf fonts/DejaVuSans.ttf
COPY  ./app.py .

# Install Lambda Runtime Interface Client
RUN pip install awslambdaric

# Required for Lambda to invoke the handler
ENTRYPOINT [ "/usr/local/bin/python", "-m", "awslambdaric" ]
# Set the Lambda handler (modify `app.lambda_handler` as needed)
CMD ["app.lambda_handler"]
