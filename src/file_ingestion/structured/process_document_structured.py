import os
import time
import json
import logging
import pandas as pd
from openai import OpenAI
import numpy as np
from sqlalchemy import create_engine
from urllib.parse import quote_plus
from src.app_utils import chat_with_gpt, create_embedding
from src.app_constants import CONTENT_BASE_PATH, GPT_EMBEDDING, STRUCTURED, EXCEL, DB, MYSQL, SNOWFLAKE
from src.boto_util import get_s3_resource
from src.file_ingestion.structured.csv_helpers import (
    create_context_for_csv_questionnaire,
    create_context_for_csv_summary,
)
from src.file_ingestion.structured.db_helpers import (
    create_context_for_db_questionnaire,
    create_context_for_db_summary,
)
from src.models import CsvFileManager, SQLManager, DBManager, SnowflakeManager, ExcelFileManager
from src.encryption import decryption, initialize_cipher_suite

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

base_path = CONTENT_BASE_PATH

def create_faq_and_summary_for_csv_or_db(client, project_id, file, data, model_type, api_key):
    token_tracker = {}
    filename = data["filename"]
    bucket_name = data['bucket_name']

    s3_list_index_path = f"{client}/{project_id}/list_index_files/{filename}/"
    local_list_index_path = f"{base_path}/{s3_list_index_path}"

    s3_faq_path = f"{client}/{project_id}/FAQ_files/{filename}/"
    local_faq_path = f"{base_path}/{s3_faq_path}"

    s3_summary_path = f"{client}/{project_id}/summary_files/{filename}/"
    local_summary_path = f"{base_path}/{s3_summary_path}"

    column_descriptions = data["column_descriptions"]

    os.makedirs(local_list_index_path)
    os.makedirs(local_faq_path)
    os.makedirs(local_summary_path)

    s3_resource = get_s3_resource()

    start = time.time()

    if file.type == STRUCTURED or file.type == EXCEL:
        ctxt = create_context_for_csv_questionnaire(data, column_descriptions)
    elif file.type == DB:
        ctxt = create_context_for_db_questionnaire(data, column_descriptions)

    qs, questionnaire_token_tracker = create_questionnaire_on_csv_or_db(ctxt, model_type, api_key)
    token_tracker.update(questionnaire_token_tracker)

    construct_questionnaire_embeddings_on_csv_or_db(
        qs, local_list_index_path, model_type, api_key
    )

    list_index_files = os.listdir(local_list_index_path)
    for list_index_file in list_index_files:
        s3_resource.Bucket(bucket_name).upload_file(
            local_list_index_path + list_index_file,
            s3_list_index_path + list_index_file,
        )
    qs = json.loads(qs)
    questions = list(qs.values())
    faq_list = []

    final_csv_or_db_token_tracker = {
        "ask_bot_csv_or_db": { model_type: { "input_tokens": 0, "output_tokens": 0 }},
        "explanation_insight": { model_type: { "input_tokens": 0, "output_tokens": 0 }},
    }
    for q in questions:
        prompt = data["prompt"]
        messages = [{"role": "user", "content": q}]
        try:
            if file.type == STRUCTURED or file.type == EXCEL:
                db_uri = data['DB_URI']
                engine = create_engine(db_uri, echo=False)
                filename = file.file_name
            elif file.type == DB:
                if data["db_type"] == MYSQL:
                    db_uri = f"mysql+pymysql://{data['username']}:{data['password']}@{data['ip']}:{data['port']}/{data['database']}"
                    engine = create_engine(db_uri, echo=False)
                    filename = data["displayname"]
                elif data["db_type"] == SNOWFLAKE:
                    engine = create_engine(
                        f'snowflake://{data["user"]}:{quote_plus(data["password"])}@{data["account"]}/{data["database"]}/{data["schema"]}?warehouse={data["warehouse"]}', echo=False
                    )
                    filename = data["displayname"]

            ans, csv_or_db_token_tracker = ask_bot_csv_or_db(
                prompt,
                data["table_name"],
                messages,
                model_type,
                filename,
                "HIGH",
                file.type,
                file.id,
                engine,
                api_key,
            )
            final_csv_or_db_token_tracker["ask_bot_csv_or_db"][model_type]["input_tokens"] += csv_or_db_token_tracker["ask_bot_csv_or_db"][model_type]["input_tokens"]
            final_csv_or_db_token_tracker["ask_bot_csv_or_db"][model_type]["output_tokens"] += csv_or_db_token_tracker["ask_bot_csv_or_db"][model_type]["output_tokens"]
            final_csv_or_db_token_tracker["explanation_insight"][model_type]["input_tokens"] += csv_or_db_token_tracker["explanation_insight"][model_type]["input_tokens"]
            final_csv_or_db_token_tracker["explanation_insight"][model_type]["output_tokens"] += csv_or_db_token_tracker["explanation_insight"][model_type]["output_tokens"]


            if file.type == STRUCTURED or file.type == EXCEL:
                engine.dispose()
            elif file.type == DB:
                if data["db_type"] == MYSQL:
                    engine.dispose()
                elif data["db_type"] == SNOWFLAKE:
                    engine.dispose()

            faq_dict = {"question": q, "answer": ans[0]}
            faq_list.append(faq_dict)
        except Exception as e:
            logger.error("skipping the question", exc_info=True)

    token_tracker.update(final_csv_or_db_token_tracker)

    with open(local_faq_path + "FAQ.txt", "w") as f:
        f.write(json.dumps(faq_list))

    list_faq_files = os.listdir(local_faq_path)
    for list_faq_file in list_faq_files:
        s3_resource.Bucket(bucket_name).upload_file(
            local_faq_path + list_faq_file,
            s3_faq_path + list_faq_file,
        )

    if file.type == STRUCTURED:
        logger.info("Created faq csv")
    elif file.type == EXCEL:
        logger.info("Created faq excel")
    elif file.type == DB:
        logger.info("Created faq db")

    faq_input = ""
    for e in faq_list:
        faq_input += f"Question: {e['question']}. Answer: {e['answer']}\n"

    csv_faq_text = (
        "Below are some questions and answers on the data to help with the summary creation: /n"
        + " "
        + faq_input
    )

    if file.type == STRUCTURED or file.type == EXCEL:
        ctxt_summary = create_context_for_csv_summary(data, column_descriptions, csv_faq_text)
    elif file.type == DB:
        ctxt_summary = create_context_for_db_summary(data, column_descriptions, csv_faq_text)

    summ, summary_token_tracker = create_summary_on_csv_or_db(ctxt_summary, model_type, api_key)
    token_tracker.update(summary_token_tracker)

    try:
        if "summary" in summ:
          summ = summ["summary"]
        else:
          summ = json.dumps(summ)

        with open(local_summary_path + "summary.md", "w") as f:
          f.write(summ)

        list_summary_files = os.listdir(local_summary_path)
        for list_summary_file in list_summary_files:
            s3_resource.Bucket(bucket_name).upload_file(
                local_summary_path + list_summary_file,
                s3_summary_path + list_summary_file,
            )

        if file.type == STRUCTURED:
            logger.info("Created summary csv")
        elif file.type == EXCEL:
            logger.info("Created summary excel")
        elif file.type == DB:
            logger.info("Created summary db")

        logger.info(time.time() - start)
        
    except Exception as e:
        logger.error("parsing the summary json failed")
        logger.error(e, exc_info=True)
    
    return token_tracker

##-----------------------------

def create_summary_on_csv_or_db(context, model_type, api_key):
    messages = [context]

    output_format = {
        "title": "summary_response",
        "description": "summary of the CSV dataset",
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "the final summary of the CSV data in plain text ONLY",
            },
        },
        "required": ["summary"],
    }
    
    token_tracker = {}
    
    try:
        messages, response, input_tokens, output_tokens = chat_with_gpt(messages=messages, temperature=0, model_type=model_type, api_key=api_key, max_tokens=16384, json_schema=output_format)
        logger.info("response ::")
        logger.info(response)
    except Exception as e:
        logger.info("sleep for 10sec", exc_info=True)
        time.sleep(10)
        try:
          messages, response, input_tokens, output_tokens = chat_with_gpt(messages=messages, temperature=0, model_type=model_type, api_key=api_key, max_tokens=16384, json_schema=output_format)
        except Exception as e:
          raise Exception(f"An error occured while trying to generate summary of CSV data using LLM: {str(e)}")
    
    token_tracker.update(
        {
            "create_summary_on_csv_or_db": {
                model_type: {"input_tokens":  input_tokens, "output_tokens": output_tokens}
            }
        }
    )

    return response, token_tracker

##-----------------------------

def create_questionnaire_on_csv_or_db(context, model_type, api_key):
    client = OpenAI(api_key=api_key)
    final_message = [context] + [{"role": "user", "content": "Lets start.."}]
    token_tracker = {}

    try:
        chat = client.chat.completions.create(
            model=model_type,
            messages=final_message,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        logger.error("sleep for 10sec", exc_info=True)
        time.sleep(10)
        chat = client.chat.completions.create(
            model=model_type,
            messages=final_message,
            temperature=0.1,
            response_format={"type": "json_object"},
        )

    token_tracker.update(
        {
            "create_questionnaire_on_csv_or_db": {
                chat.model: {"input_tokens":  chat.usage.prompt_tokens, "output_tokens": chat.usage.completion_tokens}
            }
        }
    )
    reply = chat.choices[0].message.content

    return reply, token_tracker

##-----------------------------

def construct_questionnaire_embeddings_on_csv_or_db(text, list_index_path, model_type, api_key):
    questionnaire = pd.DataFrame(columns=["questions", "node_id"])
    text = json.loads(text)
    questions = list(text.values())
    questions = pd.DataFrame(
        {"questions": questions, "node_id": np.repeat("csv", len(questions))}
    )

    questionnaire = pd.concat([questionnaire, questions]).reset_index(drop=True)

    questionnaire["embeddings"] = questionnaire.questions.apply(
        lambda x: create_embedding(x, api_key=api_key, model=GPT_EMBEDDING)
    )

    questionnaire.to_csv(list_index_path + "questionnaire.csv", index=False)

##-----------------------------

def ask_bot_csv_or_db(prompt, table_name, messages, model_type, filename, confidence, type, file_id, engine, api_key):
    token_tracker = {
        "ask_bot_csv_or_db": { model_type: { "input_tokens": 0, "output_tokens": 0 }},
        "explanation_insight": { model_type: { "input_tokens": 0, "output_tokens": 0 }},
    }

    client = OpenAI(api_key=api_key)
    final_message = prompt + messages
    try:
        chat = client.chat.completions.create(
            temperature=0,
            model=model_type,
            messages=final_message,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        logger.error("sleep for 10sec", exc_info=True)
        time.sleep(10)
        chat = client.chat.completions.create(
            temperature=0,
            model=model_type,
            messages=final_message,
            response_format={"type": "json_object"},
        )
    
    token_tracker.update(
        {
            "ask_bot_csv_or_db": {
                model_type: {"input_tokens":  chat.usage.prompt_tokens, "output_tokens": chat.usage.completion_tokens }
            }
        }
    )

    reply = chat.choices[0].message.content
    if "{" in reply:
        reply = json.loads(reply)

        if "NA" not in reply["sql"]:
            try:
                sql_query = reply["sql"].replace('%', '%%')
                df = pd.read_sql(sql_query, con=engine)
                df2 = df.replace(np.nan, 0)
                df2 = df2.round(2)
                df2 = df2.astype(str)

            except Exception as e:
                logger.info(sql_query)
                logger.error("error while executing the sql query on table", exc_info=True)
                return [
                    {
                        'filedetails': [{'displayname': filename, 'filetype': type, 'id': file_id}],
                        "confidence": "HIGH",
                        "response": "Sorry, I am unable to answer your question with the available data",
                    }
                ], token_tracker

            # add explanation of the sql result - if this errors out, still continue with the rest of the process
            expl_insight = ""
            try:
                expl_prompt = [
                    {
                        "role": "system",
                        "content": "You are a system that answers user's questions",
                    }
                ]

                expl_pretext = f"""Below is a question, the corresponding sql query and the results of the sql query.
                            Can you please describe the main insight from the result as a single line in json format - {{"answer":"value"}}?"""

                expl_pretext = (
                    expl_pretext
                    + "\n-----\n"
                    + str(messages)
                    + "\n-----\n"
                    + str(reply["sql"])
                    + "\n-----\n"
                    + str(df2.head(100))
                )

                expl_question = [{"role": "user", "content": expl_pretext}]

                expl_messages = expl_prompt + expl_question

                expl_chat = client.chat.completions.create(
                    temperature=0.1,
                    model=model_type,
                    messages=expl_messages,
                    response_format={"type": "json_object"},
                )

                expl_insight = expl_chat.choices[0].message.content
                expl_insight = json.loads(expl_insight)

                token_tracker.update(
                    {
                        "explanation_insight": {
                            model_type: {"input_tokens":  expl_chat.usage.prompt_tokens, "output_tokens": expl_chat.usage.completion_tokens}
                        }
                    }
                )

            except Exception as e:
                logger.error("Error encountered while generating explanation for the result", exc_info=True)

            reply["sql"] = reply["sql"].replace(table_name, filename)

            return [
                {
                    'filedetails': [{'displayname': filename, 'filetype': type, 'id': file_id}],
                    "confidence": confidence,
                    "response": reply["sql"],
                    "insight": expl_insight["answer"],
                    "chart": {"chartType": reply["chart"]},
                    "tableData": {
                        "headers": list(df.columns),
                        "data": df2.to_dict(orient="records"),
                    },
                }
            ], token_tracker
        else:
            return [
                {
                    'filedetails': [{'displayname': filename, 'filetype': type, 'id': file_id}],
                    "confidence": "HIGH",
                    "response": "Sorry, I am unable to answer your question with the available data",
                    "reference": "",
                    "question": "",
                }
            ], token_tracker
    else:
        output_text = (
            "Sorry, I am unable to answer your question with the available data"
        )

        return [
            {
                'filedetails': [{'displayname': filename, 'filetype': type, 'id': file_id}],
                "confidence": "HIGH",
                "response": output_text,
                "reference": "",
                "question": "",
            }
        ], token_tracker


def initialize_data(file, bucket_name, db_uri, session):
    data = {
        "bucket_name": bucket_name
    }

    if file.type == STRUCTURED:
        ext_file = session.query(CsvFileManager).filter_by(id=file.ext_id).first()
        filename = file.internal_name
        file_data = {
            "DB_URI": db_uri,
            "table_name": ext_file.table_name,
            "filename": filename,
            "column_descriptions": json.loads(ext_file.column_descriptions),
            "prompt": json.loads(ext_file.prompt),
        }
    elif file.type == EXCEL:
        ext_file = session.query(ExcelFileManager).filter_by(id=file.ext_id).first()
        filename = file.internal_name
        file_data = {
            "DB_URI": db_uri,
            "table_name": ext_file.table_name,
            "filename": filename,
            "column_descriptions": json.loads(ext_file.column_descriptions),
            "prompt": json.loads(ext_file.prompt),
        }
    elif file.type == DB:
        initialize_cipher_suite(os.getenv('CRYPTO_KEY'))
        ext_file = session.query(DBManager).filter_by(id=file.ext_id).first()
        if ext_file.db_type == MYSQL:
            sql_item = session.query(SQLManager).filter_by(id=ext_file.ext_id).first()
            file_data = {
                "username": decryption(sql_item.username),
                "password": decryption(sql_item.password),
                "db_type": MYSQL,
                "ip": decryption(sql_item.ip),
                "port": decryption(sql_item.port),
                "database": decryption(sql_item.database),
                "table_name": decryption(sql_item.table_name),
                "filename": ext_file.name,
                "column_descriptions": json.loads(ext_file.column_descriptions),
                "prompt": json.loads(ext_file.prompt),
                "displayname": ext_file.displayname,
            }
        elif ext_file.db_type == SNOWFLAKE:
            snowflake_item = session.query(SnowflakeManager).filter_by(id=ext_file.ext_id).first()
            file_data = {
                "account": decryption(snowflake_item.account),
                "user": decryption(snowflake_item.user),
                "password": decryption(snowflake_item.password),
                "db_type": SNOWFLAKE,
                "warehouse": decryption(snowflake_item.warehouse),
                "database": decryption(snowflake_item.database),
                "schema": decryption(snowflake_item.schema),
                "table_name": decryption(snowflake_item.table_name),
                "filename": ext_file.name,
                "column_descriptions": json.loads(ext_file.column_descriptions),
                "prompt": json.loads(ext_file.prompt),
                "displayname": ext_file.displayname,
            }

    data.update(file_data)

    return data
