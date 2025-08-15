import re
import os
from typing import List, Dict

import boto3
import base64
import numpy as np
import time
from openai import OpenAI
# from openai import RateLimitError

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic

from src.NotifyApp import NotifyApp
from src.app_constants import GPT_EMBEDDING
from src.boto_util import get_s3_resource
from openai import RateLimitError
from tqdm import tqdm
from dataclasses import dataclass

def cooldown_timer(seconds):
    for _ in tqdm(range(seconds), desc="Cooldown in progress", ncols=100, bar_format='{l_bar}{bar} | {remaining}s left'):
        time.sleep(1)

##-----------------------------

def encode_image(image_path):
    """
    Reads a jpeg/png image and returns a base64 encoding of the image
    """
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

##-----------------------------

def chat_with_model(model_type, api_key, messages = [],temperature = 0, max_tokens = 2000, json_schema = {}):
  """
  Invokes GPT API to chat with the model.
  """
  try:
    if model_type.startswith('gpt'):
      llm = ChatOpenAI(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)
    elif model_type.startswith('claude'):
      llm = ChatAnthropic(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)
    elif model_type.startswith('gemini'):
      llm = ChatGoogleGenerativeAI(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)

    if len(json_schema) !=0:
      if model_type.startswith('claude'):
        time.sleep(5)
      llm = llm.with_structured_output(json_schema, include_raw=True)
      response = llm.invoke(messages)
      # print(response)
      messages = messages + [response['raw']]
      input_tokens = response['raw'].usage_metadata['input_tokens']
      output_tokens = response['raw'].usage_metadata['output_tokens']
      response = response['parsed']
    else:
      if model_type.startswith('claude'):
        time.sleep(5)
      response = llm.invoke(messages)
      # print(response)
      messages = messages + [response]
      input_tokens = response.usage_metadata['input_tokens']
      output_tokens = response.usage_metadata['output_tokens']
      response = response.content

    return messages, response, input_tokens, output_tokens
  except Exception as e:
    raise e

##-----------------------------

async def async_chat_with_model(model_type, api_key, messages = [],temperature = 0, max_tokens = 2000, json_schema = {}):
  """
  Invokes GPT API to chat with the model.
  """
  try:
    if model_type.startswith('gpt'):
      llm = ChatOpenAI(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)
    elif model_type.startswith('claude'):
      llm = ChatAnthropic(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)
    elif model_type.startswith('gemini'):
      llm = ChatGoogleGenerativeAI(model = model_type, temperature = temperature, max_tokens = max_tokens, timeout = None, max_retries = 2, api_key = api_key)

    if model_type.startswith('claude'):
      time.sleep(5)

    if len(json_schema) !=0:
      llm = llm.with_structured_output(json_schema, include_raw=True)
      response = await llm.ainvoke(messages)
      print(response)
      messages = messages + [response['raw']]
      input_tokens = response['raw'].usage_metadata['input_tokens']
      output_tokens = response['raw'].usage_metadata['output_tokens']
      response = response['parsed']
    else:
      response = await llm.ainvoke(messages)
      messages = messages + [response]
      input_tokens = response.usage_metadata["input_tokens"]
      output_tokens = response.usage_metadata["output_tokens"]
      response = response.content

    return messages, response, input_tokens, output_tokens
  except Exception as e:
    raise Exception(f"An error occured while calling async chat_with_model as {str(e)}")

##-----------------------------

def chat_with_gpt(model_type, api_key, messages=[], temperature=0, max_tokens=2000, json_schema={}):
    """
    Invokes GPT API to chat with the model.
    """
    try:
        llm = ChatOpenAI(model=model_type, temperature=0, max_tokens=max_tokens, api_key=api_key)
        if len(json_schema) != 0:
            llm = llm.with_structured_output(json_schema, include_raw=True)
            response = llm.invoke(messages)
            # print(response)
            messages = messages + [response['raw']]
            input_tokens = response['raw'].usage_metadata['input_tokens']
            output_tokens = response['raw'].usage_metadata['output_tokens']
            response = response['parsed']
        else:
            response = llm.invoke(messages)
            # print(response)
            messages = messages + [response]
            input_tokens = response.usage_metadata['input_tokens']
            output_tokens = response.usage_metadata['output_tokens']
            response = response.content

        return messages, response, input_tokens, output_tokens
    except Exception as e:
        raise e


##-----------------------------

async def async_chat_with_gpt(model_type, api_key, messages = [],temperature = 0, max_tokens = 2000, json_schema = {}):
  """
  Invokes GPT API to chat with the model.
  """
  try:
    llm = ChatOpenAI(model = model_type, temperature = temperature, max_tokens = max_tokens, api_key = api_key)
    if len(json_schema) !=0:
      llm = llm.with_structured_output(json_schema, include_raw=True)
      response = await llm.ainvoke(messages)
      messages = messages + [response['raw']]
      input_tokens = response['raw'].usage_metadata['input_tokens']
      output_tokens = response['raw'].usage_metadata['output_tokens']
      response = response['parsed']
    else:
      response = await llm.ainvoke(messages)
      messages = messages + [response]
      input_tokens = response.usage_metadata["input_tokens"]
      output_tokens = response.usage_metadata["output_tokens"]
      response = response.content
    
    return messages, response, input_tokens, output_tokens
  
  except Exception as e:
    raise e

##-----------------------------

def create_embedding(text, api_key, model=GPT_EMBEDDING):
    """
    Creates a embedding vector representation for the passage
    """
    client = OpenAI(api_key=api_key)
    text = re.sub(r'\s+', ' ', text)
    text = text.replace("\n", " ")
    text = text.strip()
    if text is None:
        text = ""
    try:
        embedding = client.embeddings.create(input=[text], model=model).data[0].embedding
        return embedding
    except:
        embedding = []
        print("Error in creating embedding for text: ", text)
        raise Exception("Error in creating embedding for text: ", text)



##----------------------------

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


##----------------------------

def confidence_string(confidence_level):
    if confidence_level >= 0.85:
        return "HIGH"
    elif confidence_level < 0.85 and confidence_level >= 0.7:
        return "MEDIUM"
    else:
        return "LOW"


##-----------------------------

def download_files_from_s3(bucket_name, s3_file_path, local_file_path, filename):
    # Define S3 credentials
    bucket_name = bucket_name
    s3_resource = get_s3_resource()

    # Download the file
    try:
        os.makedirs(local_file_path, exist_ok=True)
        s3_resource.Bucket(bucket_name).download_file(s3_file_path + filename, local_file_path + filename)
        print(f"Downloaded files in S3 from {s3_file_path}")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Couldn't download files in S3 from {s3_file_path}: {e}")


##-----------------------------

def upload_files_to_s3(bucket_name, s3_file_path, local_file_path):
    # Define S3 credentials
    bucket_name = bucket_name
    s3_resource = get_s3_resource()

    # Upload to S3
    try:
        for root, dirs, files in os.walk(local_file_path):
            for file in files:
                # Construct the full local path
                full_local_file_path = os.path.join(root, file)

                # Construct the S3 key (path) by combining s3_prefix with the relative path of the file
                relative_path = os.path.relpath(full_local_file_path, local_file_path)
                full_s3_file_path = os.path.join(s3_file_path, relative_path).replace("\\", "/")

                # Upload the file to S3
                print(f"Uploading {full_local_file_path} to s3://{bucket_name}/{full_s3_file_path}")
                s3_resource.Bucket(bucket_name).upload_file(full_local_file_path, full_s3_file_path)

        print(f"Uploaded files in {local_file_path} to S3")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Couldn't upload files in {local_file_path} to S3: {e}")

##-----------------------------

class StructuredRecordLimitError(Exception):
    """ Custom Exception raised when a structured record is too long default > 200 rows"""
    pass

def get_annotation_limit():
    value = os.getenv('annotation_limit')
    if value is None:
        raise ValueError(f"Environment variable annotation_limit is not set.")

    try:
        int_value = int(value)
    except ValueError:
        raise ValueError(f"Environment variable annotation_limit must be an integer, got '{value}'.")

    return int_value

@dataclass
class ProcessingConfig:
    client: str
    project_id: str
    filename: str
    model_type: str
    model_type_low_cost: str
    llm_api_key: str
    emb_api_key: str
    bucket_name: str
    process_images: bool
    notify_app: NotifyApp
    download_from_s3: bool
    upload_to_s3: bool

@dataclass
class AnsweringConfig:
  client: str
  project_id: str
  filenames: List[Dict]
  query: str
  model_type: str
  llm_api_key: str
  emb_api_key: str
  bucket_name: str