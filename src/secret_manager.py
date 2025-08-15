import boto3
import os
import json
from urllib.parse import quote_plus


def setup_secret_details():
    print("Using Secret manager")
    # Initialize Secrets Manager client
    region_name = os.environ['region_name']
    client = boto3.client('secretsmanager', region_name=region_name)

    #Env Name
    environment = os.environ['environment']

    secret_name = get_secret_name(environment)

    if secret_name is None:
        raise Exception(f'Secret name is missing {environment}')


    # Fetch secret
    secret_value = client.get_secret_value(SecretId=secret_name)
    secret_dict = json.loads(secret_value['SecretString'])

    # Extract and safely encode values
    DB_URI = secret_dict["DB_URI"].replace("mysql://", "mysql+pymysql://")
    CRYPTO_KEY = secret_dict["CRYPTO_KEY"]
    OPENAI_API_KEY = secret_dict["OPENAI_API_KEY"]


    os.environ["DB_URI"] = DB_URI
    os.environ["CRYPTO_KEY"] = CRYPTO_KEY

    #TODO setup embedd, llm key based on model type, for now hardcoded
    os.environ['emb_api_key'] = OPENAI_API_KEY
    os.environ['llm_api_key'] = OPENAI_API_KEY
    os.environ['open_api_key'] = OPENAI_API_KEY

def get_secret_name(environment):
    if environment in ['production', 'development', 'internalprod', 'local']:
        return f"docqna-{environment}"
    return None
