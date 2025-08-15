import json
import os
import traceback
import logging

from src.app_constants import CONTENT_BASE_PATH, STATIC_FILES_PATH, DocumentTask, DocumentAction
from src.app_utils import StructuredRecordLimitError, AnsweringConfig
from src.boto_util import upload_s3_file, get_s3_client, delete_s3_objects, send_sqs
from src.chat.prepare_source_details import prepare_structured_documents, prepare_unstructured_document
from src.chat.unstructured.process_reference import get_answers_file_level, get_response_summary, process_file_tags
from src.chat.structured.structured import ask_bot_csv_excel_db
from src.db_connection import get_session
from src.encryption import initialize_cipher_suite
from src.models import Chat, User
from src.token_tracker import token_usage
from src.secret_manager import setup_secret_details

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Base paths
base_path = CONTENT_BASE_PATH
static_path = STATIC_FILES_PATH

def handle_chat(action, payload):
    """
    Handles chat-based tasks like structured/unstructured file processing and summarization.

    Parameters:
        action (str): The type of action to perform.
        payload (dict): The payload with task-specific input.

    Returns:
        dict: Result with status code and body.
    """
    logger.info("Initializing DB session and environment setup.")
    setup_secret_details()
    db_uri = os.getenv('DB_URI')
    session = get_session(db_uri)

    # Track S3 files to delete after summary
    delete_s3_files = []

    # Environment variables
    bucket_name = os.getenv("AWS_BUCKET_NAME")

    # Extract payload variables
    execution_name = payload['execution_name']
    client = payload['client']
    project_id = payload['project_id']
    user_id = payload['user_id']
    query = payload['query']
    model_type = payload['model_type']
    task_name = payload['task_name']
    chat_id = payload['chat_id']
    socket_id = payload['socket_id']
    room = payload['room']
    emb_api_key = os.getenv('emb_api_key')
    llm_api_key = os.getenv('llm_api_key')
    open_api_key = os.getenv('open_api_key')

    logger.info(f"Task: {task_name}, Project: {project_id}, Client: {client}")

    # Create Directory In tmp folder
    os.makedirs(f"{base_path}/{client}/{project_id}/uploaded_files", exist_ok=True)
    os.makedirs(f"{base_path}/environments/", exist_ok=True)
    os.makedirs(f"{static_path}/", exist_ok=True)

    chat = session.query(Chat).filter_by(id=chat_id).first()
    current_user = session.query(User).filter_by(id=user_id).first()

    try:
        if task_name == DocumentTask.ProcessStructured:
            initialize_cipher_suite(os.getenv('CRYPTO_KEY'))
            logger.info("Processing structured document.")
            file_ids = payload['file_data']
            s3_prefix = f"stepfunction-metadata/{execution_name}/{task_name}/structure.json"
            response, file_token = ask_bot_csv_excel_db(
                client=client,
                project_id=project_id,
                filenames=prepare_structured_documents(session=session, file_ids=file_ids),
                model_type=model_type,
                api_key=open_api_key,
                query=query
            )
            input_tokens = 0
            output_tokens = 0
            for function_name, models in file_token.items():
                for model_name, tokens in models.items():
                    input_tokens += tokens['input_tokens']
                    output_tokens += tokens['output_tokens']

            file_token = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens
            }

            upload_s3_file(bucket_name, s3_prefix, response)

            send_sqs({
                'code': 200,
                "action": action,
                'task_name': task_name,
                "chat_id": chat_id,
                's3_prefix': s3_prefix,
                'socket_id': socket_id,
                'room': room
            })

            return {
                "code": 200,
                "body": {
                    's3_prefix': s3_prefix,
                    'file_token': file_token,
                    'task_name': task_name,
                }
            }

        elif task_name == DocumentTask.ProcessUnstructured:
            logger.info("Processing unstructured document.")
            file_data = prepare_unstructured_document(session,  payload['file_data'])
            document_name = file_data['filename'].split('.')[0]
            s3_prefix = f"stepfunction-metadata/{execution_name}/{task_name}/{document_name}.json"

            a_config = AnsweringConfig(
                client=client,
                project_id=project_id,
                filenames=[],
                query=query,
                model_type=model_type,
                llm_api_key=llm_api_key,
                emb_api_key=emb_api_key,
                bucket_name=bucket_name
            )
            response, file_token = get_answers_file_level(
                config=a_config, file_data=file_data
            )

            upload_s3_file(bucket_name, s3_prefix, response)

            send_sqs({
                'code': 200,
                "action": action,
                'task_name': task_name,
                "chat_id": chat_id,
                'socket_id': socket_id,
                's3_prefix': s3_prefix,
                'room': room
            })

            return {
                "code": 200,
                "body": {
                    's3_prefix': s3_prefix,
                    'file_token': file_token,
                    'task_name': task_name
                }
            }

        elif task_name == DocumentTask.ChatSummary:
            logger.info("Starting chat summary generation.")
            results = payload['results']
            document_list = payload['document_list']
            unstructured_filenames = [
                prepare_unstructured_document(session, doc['payload']) for doc in document_list if doc['task_name'] == DocumentTask.ProcessUnstructured
            ]

            a_config = AnsweringConfig(
                client=client,
                project_id=project_id,
                filenames=unstructured_filenames,
                query=query,
                model_type=model_type,
                llm_api_key=llm_api_key,
                emb_api_key=emb_api_key,
                bucket_name=bucket_name
            )

            token_tracker = {}
            input_tokens_count = 0
            output_tokens_count = 0
            possible_responses = []
            answers = []
            summary = ''
            tag_level_responses = []
            tag_comparison_summary = ''

            for result in results:
                if result.get('body') and result['code'] == 200:
                    result_task_name = result['body']['task_name']
                    s3_key = result['body']['s3_prefix']
                    delete_s3_files.append({'Key': s3_key})

                    s3_client = get_s3_client()
                    file_obj = s3_client.get_object(Bucket=bucket_name, Key=s3_key)
                    data = json.loads(file_obj["Body"].read().decode("utf-8"))

                    if data:
                        answers.append(data)
                        if result_task_name == DocumentTask.ProcessUnstructured:
                            possible_responses.append(data)

                    input_tokens_count += result['body']['file_token']['input_tokens']
                    output_tokens_count += result['body']['file_token']['output_tokens']
                else:
                    logger.warning(f"Skipping failed result: {result}")

            token_tracker["files-response"] = {
                model_type: {
                    "input_tokens": input_tokens_count,
                    "output_tokens": output_tokens_count
                }
            }

            s3_summary_prefix = ''

            if len(unstructured_filenames) > 0:

                if len(possible_responses) > 1:
                    logger.info("Generating summary from multiple responses.")
                    summary, file_token = get_response_summary(
                        config=a_config, possible_responses=possible_responses
                    )
                    token_tracker["final-responses-summary"] = {
                        model_type: {
                            "input_tokens": file_token['input_tokens'],
                            "output_tokens": file_token['output_tokens']
                        }
                    }
                elif len(possible_responses) == 1:
                    summary = possible_responses[0]['response']


                if len(possible_responses) > 0:
                    #Token Tracker, updating it internally already
                    tag_level_responses, tag_comparison_summary, token_tracker = process_file_tags(
                        client, project_id, unstructured_filenames, possible_responses, token_tracker, model_type, query, llm_api_key, emb_api_key, bucket_name
                    )
                else:
                    logger.warning("No relevant responses found for summarization.")
                    possible_responses = [{
                        'response': 'Apologies but your query does not look relevant to any of the selected files.',
                        'references': [], 'pointers': [], 'questions': [], 'confidence': 'HIGH',
                        'filedetails': [{'displayname': f['displayname'], 'filetype': f['filetype'], 'id': f['id']}
                                        for f in unstructured_filenames]
                    }]
                    summary = ""
                

                s3_summary_prefix = f"stepfunction-metadata/{execution_name}/{task_name}/summary.json"

                response = {
                    'file_responses': possible_responses,
                    'summarised_response': summary,
                    'tag_level_responses': tag_level_responses,
                    'tag_comparison_summary': tag_comparison_summary,
                }

                upload_s3_file(bucket_name, s3_summary_prefix, response)

                send_sqs({
                    'code': 200,
                    "action": action,
                    'task_name': task_name,
                    "chat_id": chat_id,
                    'socket_id': socket_id,
                    's3_prefix': s3_summary_prefix,
                    'room': room
                })

            token_usage(session=session, project_id=project_id, current_user=current_user, module_name="chat-qa", token_tracker=token_tracker)
            
            # Update chat dialog in DB
            dialog = json.loads(chat.dialog)
            #TODO NIKHIL fix references
            dialog["answer"] = [{**a, "references": []} for a in answers]
            dialog["summary"] = summary
            dialog["tag_level_responses"] = tag_level_responses
            dialog["tag_comparison_summary"] = tag_comparison_summary
            chat.dialog = json.dumps(dialog, default=str)
            if len(answers) == 0:
                chat.is_delete = True

            session.commit()

            return {
                "code": 200,
                "body": {
                    's3_prefix': s3_summary_prefix
                }
            }

        else:
            logger.error(f"Unknown task: {task_name}")
            return {
                "code": 500,
                "body": f"Action: {action}, Unknown TaskName: {task_name}"
            }

    except StructuredRecordLimitError as e:
        logger.warning(f"StructuredRecordLimitError: {e}")
        send_sqs({
            'code': 500,
            "action": action,
            'task_name': task_name,
            'socket_id': socket_id,
            "chat_id": chat_id,
            "msg": str(e),
            'annotation_error': True,
            'room': room
        })

        return {
            "code": 500,
            "body": {
                "msg": str(e),
                'annotation_error': True
            }
        }

    except Exception as e:
        logger.error(f"Unexpected error occurred: {e}")
        logger.debug(traceback.format_exc())
        send_sqs({
            'code': 500,
            "message": str(e),
            "traceback": traceback.format_exc(),
            "action": action,
            "socket_id": socket_id,
            'task_name': task_name,
            "chat_id": chat_id,
            "room": room
        })

        session.close()

        if task_name == DocumentTask.ChatSummary:
            if delete_s3_files:
                logger.info(f"Deleting intermediate S3 files: {delete_s3_files}")
                delete_s3_objects(bucket_name, delete_s3_files)

            raise e

        return {
            'code': 500,
            "body": {"error": str(e)}
        }

    finally:
        if delete_s3_files:
            logger.info(f"Deleting intermediate S3 files: {delete_s3_files}")
            delete_s3_objects(bucket_name, delete_s3_files)

        session.close()
