import logging
import traceback

from src.app_constants import DocumentAction
from src.chat.handle_chat import handle_chat
from src.file_ingestion.handle_file_ingestion import handle_file

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

def lambda_handler(event, context):
    """
    AWS Lambda handler function to route requests based on the specified action.

    Parameters:
    - event (dict): The incoming event from AWS Lambda trigger. Expected to contain 'action' and 'payload'.
    - context (LambdaContext): AWS context object for metadata like request ID.

    Returns:
    - dict: Response from the respective handler function.
    """
    # Log context and event metadata
    logger.info(f"AWS Request ID: {context.aws_request_id if context else 'N/A'}")
    logger.info(f"Event received: {event}")

    # Extract action and payload from the event
    action = event.get('action')
    payload = event.get('payload')

    if not action or not payload:
        logger.warning("Missing 'action' or 'payload' in the event.")
        return {
            "statusCode": 400,
            "body": "Missing 'action' or 'payload' in the event."
        }

    # Route to the appropriate handler
    if action == DocumentAction.FileIngestion:
        logger.info("Routing to File Ingestion handler.")
        return handle_file(action, payload)

    elif action == DocumentAction.ChatQA:
        logger.info("Routing to Chat QA handler.")
        return handle_chat(action, payload)

    else:
        logger.warning(f"Unknown action received: {action}")
        return {
            "statusCode": 400,
            "body": f"Unknown action: {action}"
        }
