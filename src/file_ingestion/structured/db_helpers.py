import pandas as pd
from sqlalchemy import create_engine
from io import StringIO
from langchain_core.messages import SystemMessage
import json
import logging
from urllib.parse import quote_plus
from src.app_constants import MYSQL, SNOWFLAKE

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def create_context_for_db_questionnaire(data, columns_description):
    """
    Create a context for generating a list of interesting questions based on the provided database sample data.

    Parameters:
    - data (dict): Dictionary containing database connection details.
    - columns_description (list): List of dictionaries describing columns in the database table.

    Returns:
    - dict: Context information for generating questions.
    """
    logger.info("Creating context for generating database-related questions.")
    length_of_columns = len(columns_description)
    column_text = ""
    count = 1

    # Create the column description text
    for column in columns_description:
        column_text += f" - {column['name']} {column['description']}"
        if count != length_of_columns:
            column_text += "\n"
        count += 1

    # Connect to the appropriate database (MySQL or Snowflake) and retrieve data
    if data["db_type"] == MYSQL or data["db_type"] == SNOWFLAKE:
        if data["db_type"] == MYSQL:
            DB_URI = f"mysql+pymysql://{data['username']}:{data['password']}@{data['ip']}:{data['port']}/{data['database']}"
            engine = create_engine(DB_URI, echo=False)
            db_query_1 = f"SELECT * FROM `{data['table_name']}` LIMIT 10"
            db_query_2 = f"SELECT COUNT(*) FROM `{data['table_name']}`"
            logger.info("Connected to MySQL database.")
        elif data["db_type"] == SNOWFLAKE:
            engine = create_engine(
                        f'snowflake://{data["user"]}:{quote_plus(data["password"])}@{data["account"]}/{data["database"]}/{data["schema"]}?warehouse={data["warehouse"]}', echo=False
            )
            db_query_1 = f"SELECT * FROM {data['table_name']} LIMIT 10"
            db_query_2 = f"SELECT COUNT(*) FROM {data['table_name']}"
            logger.info("Connected to Snowflake database.")

        # Retrieve sample data
        df = pd.read_sql(db_query_1, con=engine)
        csv_buffer = StringIO()
        df.to_csv(csv_buffer, sep="|", index=False)
        sample_data = csv_buffer.getvalue()
        logger.info("Sample data retrieved and converted to CSV format.")

        # Retrieve the total number of records
        df = pd.read_sql(db_query_2, con=engine)
        total_data_rows = 0
        if len(df) == 1:
            df.columns = (
                df.columns.str.lower()
            )  # Handle capitalized columns in Snowflake
            total_data_rows = df["count(*)"][0]
        logger.info("Total number of data rows retrieved: %d", total_data_rows)

    # Create the context with the retrieved data
    context = {
        "role": "system",
        "content": f"""Create 20 interesting questions that can be answered using SQL queries to generate summary and insights on the dataset described below.
        Return the 20 questions in json format like this: {{"question1": "value1", "question2":"value2",...,"question20":"value20"}}.
        Take into account the following points about the data:
        {column_text}
        - The actual data has {total_data_rows} rows, below is just a sample of 10 rows
        
        ------
        {sample_data}
        """,
    }

    if data["db_type"] == MYSQL:
        engine.dispose()
    elif data["db_type"] == SNOWFLAKE:
        engine.dispose()

    logger.info("Context for generating database-related questions created.")
    return context


def create_context_for_db_summary(data, columns_description, csv_faq_text):
    """
    Create a context for generating a summary of the provided database sample data.

    Parameters:
    - data (dict): Dictionary containing database connection details.
    - columns_description (list): List of dictionaries describing columns in the database table.
    - csv_faq_text (str): FAQ text to be included in the summary context.

    Returns:
    - dict: Context information for generating a summary.
    """
    logger.info("Creating context for generating a database summary.")
    length_of_columns = len(columns_description)
    column_text = ""
    count = 1

    # Create the column description text
    for column in columns_description:
        column_text += f" - {column['name']} {column['description']}"
        if count != length_of_columns:
            column_text += "\n"
        count += 1

    # Connect to the appropriate database (MySQL or Snowflake) and retrieve data
    if data["db_type"] == MYSQL or data["db_type"] == SNOWFLAKE:
        if data["db_type"] == MYSQL:
            DB_URI = f"mysql+pymysql://{data['username']}:{data['password']}@{data['ip']}:{data['port']}/{data['database']}"
            engine = create_engine(DB_URI, echo=False)
            db_query_1 = f"SELECT * FROM `{data['table_name']}` LIMIT 10"
            db_query_2 = f"SELECT COUNT(*) FROM `{data['table_name']}`"
            logger.info("Connected to MySQL database.")
        elif data["db_type"] == SNOWFLAKE:
            engine = create_engine(
                        f'snowflake://{data["user"]}:{quote_plus(data["password"])}@{data["account"]}/{data["database"]}/{data["schema"]}?warehouse={data["warehouse"]}', echo=False
            )
            db_query_1 = f"SELECT * FROM {data['table_name']} LIMIT 10"
            db_query_2 = f"SELECT COUNT(*) FROM {data['table_name']}"
            logger.info("Connected to Snowflake database.")

        # Retrieve sample data
        df = pd.read_sql(db_query_1, con=engine)
        csv_buffer = StringIO()
        df.to_csv(csv_buffer, sep="|", index=False)
        sample_data = csv_buffer.getvalue()
        logger.info("Sample data retrieved and converted to CSV format.")

        # Retrieve the total number of records
        df = pd.read_sql(db_query_2, con=engine)
        total_data_rows = 0
        if len(df) == 1:
            df.columns = (
                df.columns.str.lower()
            )  # Handle capitalized columns in Snowflake
            total_data_rows = df["count(*)"][0]
        logger.info("Total number of data rows retrieved: %d", total_data_rows)

    # Create the context with the retrieved data and FAQ text
    context = SystemMessage(
            content = f"""
            Create a 10 line summary of the the provided dataset.
            Return your answer as a json object, with the key name as "summary" and the value as the generated summary
            Take into account the following points about the data:
            {column_text}
            - The actual data has {total_data_rows} rows, below is just a sample of 10 rows
            ------
            {sample_data}
            ------
            {csv_faq_text}
            ------
            """
    )

    if data["db_type"] == MYSQL:
        engine.dispose()
    elif data["db_type"] == SNOWFLAKE:
        engine.dispose()

    logger.info("Context for generating a database summary created.")
    return context
