import uuid
import logging
from sqlalchemy import func, Float
from datetime import datetime, date
from src.models import ModelPrice, TokenUsage

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def calculate_total_cost(input_tokens, output_tokens, model_name, model_prices):
    """
    Calculate the total cost of processing input and output tokens based on the model's pricing.
    
    Args:
        input_tokens (int): The number of input tokens used.
        output_tokens (int): The number of output tokens generated.
        model_name (str): The name of the model used for processing.
        model_prices (dict): A dictionary containing model pricing details. 
                             Example:
                             {
                                 "model_name": {
                                     "cost_per_1M_input_tokens": float,
                                     "cost_per_1M_output_tokens": float
                                 }
                             }

    Returns:
        float: The total cost of processing, or 0 if the model_name is not found.
    """
    try:
        # Check if the model_name exists in model_prices
        if model_name not in model_prices:
            logging.error(f"Model name '{model_name}' not found in model_prices. Returning cost as 0.")
            return 0

        # Retrieve model pricing details
        model_price = model_prices[model_name]
        logging.debug(f"Retrieved pricing for model '{model_name}': {model_price}")

        # Calculate cost for input and output tokens
        input_cost = (input_tokens / 10**6) * model_price["cost_per_1M_input_tokens"]
        output_cost = (output_tokens / 10**6) * model_price["cost_per_1M_output_tokens"]

        # Calculate the total cost
        total_cost = input_cost + output_cost

        return total_cost

    except Exception as e:
        # Log any unexpected exception
        logging.error(f"An error occurred while calculating total cost: {e}", exc_info=True)
        return 0


def token_usage(session, project_id, current_user, module_name, token_tracker):
    """
    Track token usage and calculate credit costs for various models and functions.

    Args:
        session (Session): SQLAlchemy session.
        project_id (int): The ID of the project.
        current_user (object): The current logged-in user.
        module_name (str): The name of the module where the tokens were used.
        token_tracker (dict): A nested dictionary tracking input/output tokens by function and model.
    """
    try:
        client_id = current_user.client_id
        user_id = current_user.id
        request_id = uuid.uuid4()

        logging.info(f"Started processing token usage for user_id={user_id}, project_id={project_id}")

        # Fetch model prices valid for the current date
        current_date = date.today()
        filtered_model_prices = session.query(ModelPrice).filter(
            ModelPrice.start_date <= current_date,
            ModelPrice.end_date >= current_date
        ).all()

        model_prices = {
            mp.model_name: {
                "cost_per_1M_input_tokens": float(mp.cost_per_1M_input_tokens),
                "cost_per_1M_output_tokens": float(mp.cost_per_1M_output_tokens),
            }
            for mp in filtered_model_prices
        }

        logging.info(f"Fetched model prices for {len(model_prices)} models.")

        records = []
        for function_name, models in token_tracker.items():
            for model_name, tokens in models.items():
                total_cost = calculate_total_cost(
                    tokens['input_tokens'], tokens['output_tokens'], model_name, model_prices
                )
                logger.info(f"Token Usage - {total_cost}")
                logger.info(f"Token Usage RequestId - {request_id}")
                records.append({
                    'project_id': project_id,
                    'user_id': user_id,
                    'client_id': client_id,
                    'request_id': request_id,
                    'module_name': module_name,
                    'function_name': function_name,
                    'input_tokens': tokens['input_tokens'],
                    'output_tokens': tokens['output_tokens'],
                    'model_name': model_name,
                    'created_at': datetime.now(),
                    'credit_used': total_cost
                })
                logging.debug(
                    f"Processed function_name='{function_name}', model_name='{model_name}', "
                    f"input_tokens={tokens['input_tokens']}, output_tokens={tokens['output_tokens']}, total_cost={total_cost:.6f}"
                )

        if records:
            session.bulk_insert_mappings(TokenUsage, records)
            session.commit()

        result = (
            session.query(
                func.sum(func.cast(TokenUsage.credit_used, Float)).label("total_credit_used")
            )
            .filter(TokenUsage.user_id == current_user.id)
            .scalar()
        )

        if result is not None:
            current_user.credit_used = result
            session.commit()
            logging.info(f"Updated total credit used for user_id={current_user.id} to {result:.6f}")

    except Exception as e:
        logging.error(f"An error occurred in token_usage: {e}", exc_info=True)