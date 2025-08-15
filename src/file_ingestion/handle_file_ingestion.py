import os
import shutil
import traceback
import logging
from src.NotifyApp import NotifyApp
from src.app_constants import FONT_TMP, FONTS_FILES_PATH, AUDIO, GOOGLE_DRIVE, DocumentTask
from src.db_connection import get_session
from src.app_utils import ProcessingConfig
from src.file_ingestion.unstructured.process_document_unstructured import process_document
from src.file_ingestion.unstructured.transcribe import process_transcription
from src.file_ingestion.structured.process_document_structured import initialize_data, create_faq_and_summary_for_csv_or_db
from src.secret_manager import setup_secret_details
from src.encryption import initialize_cipher_suite
from src.models import FileManager, User
from src.token_tracker import token_usage

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def handle_file(action, payload):
    """
    Handles processing of a file based on the task specified in the payload.

    Parameters:
    - action: str - The action to be taken (e.g., "PROCESS")
    - payload: dict - Information including file metadata, project info, model config, etc.

    Returns:
    - dict: Response containing status of the task execution.
    """

    logger.info("Starting file handling operation.")

    # Retrieve database URI from secret manager and initiate session
    setup_secret_details()
    db_uri = os.getenv('DB_URI')
    emb_api_key = os.getenv('emb_api_key')
    llm_api_key = os.getenv('llm_api_key')
    open_api_key = os.getenv('open_api_key')
    session = get_session(db_uri)

    # Environment and S3 Configuration
    env = os.getenv('environment')
    bucket_name = os.getenv("AWS_BUCKET_NAME")

    file_id = payload['file_id']
    user_id = payload['user_id']

    file = session.query(FileManager).filter_by(id=file_id).first()
    current_user = session.query(User).filter_by(id=user_id).first()

    project_id =file.project_id
    filename = file.internal_name
    process_images = file.process_images
    doc_type = file.type

    # Extracting payload fields
    #TODO find payload value from chat_id
    client = payload['client']
    model_type = payload['model_type']
    model_type_low_cost = payload['model_type2']
    task_name = payload['task_name']
    # model_type2 = payload['model_type2']
    is_media = payload['is_media']
    logger.info(f"Payload received: task_name={task_name}, doc_type={doc_type}, file_id={file_id}, project_id={project_id}")

    # Ensure temp font directory exists and copy font files
    os.makedirs(os.path.dirname(FONT_TMP), exist_ok=True)
    shutil.copy(FONTS_FILES_PATH, FONT_TMP)
    logger.info("Font files copied to temp directory.")

    # Initialize NotifyApp for progress reporting
    notify_app = NotifyApp(
        env=env,
        payload={
            'action': action,
            'status': "PROCESSING",
            'file_id': file_id,
            'project_id': project_id,
            'progress': 10,
            'message': None,
            "result": None
        }
    )

    token_tracker = {}

    try:
        config = ProcessingConfig(
            client=client,
            project_id=project_id,
            filename=filename,
            model_type=model_type,
            model_type_low_cost=model_type_low_cost,
            llm_api_key=llm_api_key,
            emb_api_key=emb_api_key,
            bucket_name=bucket_name,
            process_images=process_images,
            notify_app=notify_app,
            download_from_s3=True,
            upload_to_s3=True
        )
        if task_name == DocumentTask.ProcessUnstructured:

            # Audio or Google Drive file → Generate transcript
            if is_media:
                job_name = payload['job_name']
                logger.info("Starting transcript generation for audio or Google Drive file.")
                notify_app.send_progress(progress=15, message='Creating Transcript')
                audio_token_tracker = process_transcription(
                    job_name=job_name,
                    client=client,
                    project_id=project_id,
                    text_filename=filename,
                    model_type=model_type,
                    api_key=open_api_key
                )
                token_tracker.update(audio_token_tracker)
                logger.info("Completed audio transcription.")

            # Process the document for downstream tasks (indexing, summarization, etc.)
            logger.info("Starting unstructured document processing.")
            nodes_status, list_index_status, vector_index_status, summary_status, faq_status = process_document(
                config=config
            )

            # Aggregate tokens from each task step
            for status in [nodes_status, list_index_status, summary_status, faq_status]:
                if status:
                    token_tracker.update(status['token_tracker'])

            # Update file status
            file.is_queued = False
            session.commit()
            logger.info("Unstructure document processing completed successfully. Committed to DB.")

            # Send result notification
            token_usage(session=session, project_id=project_id, current_user=current_user, module_name="file-ingestion", token_tracker=token_tracker)
            notify_app.send_result(result={})
            logger.info("Success notification sent.")

            return {
                'body': {
                    'action': action,
                    'task_name': task_name
                }
            }

        elif task_name == DocumentTask.ProcessStructured:
            logger.info("Starting structured document processing.")

            file_data = initialize_data(file, bucket_name, db_uri, session)

            notify_app.send_progress(progress=30, message='Started FAQ')

            structured_token_tracker = create_faq_and_summary_for_csv_or_db(client, project_id, file, file_data, model_type, open_api_key)
            token_tracker.update(structured_token_tracker)

            # Update file status
            file.is_queued = False
            session.commit()
            logger.info("Structured document processing completed successfully. Committed to DB.")

            # Send result notification
            token_usage(session=session, project_id=project_id, current_user=current_user, module_name="file-ingestion", token_tracker=token_tracker)
            notify_app.send_result(result={})
            logger.info("Success notification sent.")

            return {
                'body': {
                    'action': action,
                    'task_name': task_name
                }
            }

        else:
            logger.warning(f"Unknown task name received: {task_name}")
            return {
                "body": f"Action : {action} Unknown TaskName : {task_name}"
            }

    except Exception as e:
        # On failure: update DB, send notification, and log traceback
        file.is_queued = False
        file.is_delete = True
        session.commit()
        session.close()
        tb_str = traceback.format_exc()
        traceback.print_exc()
        notify_app.send_failure(message=str(e), traceback_str=tb_str)
        raise e

    finally:
        session.close()
