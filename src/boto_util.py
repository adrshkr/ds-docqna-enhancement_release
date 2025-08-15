import os
import uuid
import json
import boto3
from datetime import datetime, date
from decimal import Decimal
import logging

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

def get_s3_client():
    return boto3.client('s3')

def get_sqs_client():
    return boto3.client('sqs')

def get_s3_resource():
    return boto3.resource('s3')

def get_lambda_client():
    region_name = os.environ['region_name']
    return boto3.client('lambda',
                 region_name=region_name
                 )
def send_sqs(payload):
    sqs = get_sqs_client()
    queue_url = os.environ['sqs_url']
    sqs.send_message(
        QueueUrl=queue_url,
        MessageBody=json.dumps(payload, default=str),
        MessageGroupId='group1',  # required for FIFO
        MessageDeduplicationId=str(uuid.uuid4())  # optional: use to avoid duplicates
    )


def upload_s3_file(bucket_name, key, payload):
    s3 = get_s3_client()
    s3.put_object(
        Bucket=bucket_name,
        Key=key,
        Body=json.dumps(payload, default=str),
        ContentType='application/json'
    )

def delete_s3_objects(bucket_name, objects):
    s3 = get_s3_client()
    response = s3.delete_objects(
        Bucket=bucket_name,
        Delete={
            'Objects': objects,
            'Quiet': False  # Set to True if you don't want a detailed response
        }
    )
    print("Deleted:", response.get('Deleted', []))
    print("Errors:", response.get('Errors', []))