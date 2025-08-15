import json
import pandas as pd
from sqlalchemy import create_engine
from langchain_core.messages import SystemMessage
from io import StringIO
import logging

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def create_context_for_csv_questionnaire(data, columns_description):
    """
    Create a system context for generating interesting SQL-based questions for a CSV dataset.

    Parameters:
    - table_name: The name of the table to be queried.
    - columns_description: A list of dictionaries with column names and descriptions.

    Returns:
    - A dictionary representing the system context.
    """
    try:
        engine = create_engine(data["DB_URI"], echo=False)

        # Build the column description text
        length_of_columns = len(columns_description)
        column_text = ""
        count = 1
        for column in columns_description:
            column_text += f" - {column['name']} {column['description']}"
            if count != length_of_columns:
                column_text += "\n"
            count += 1

        # Fetch a sample of 10 rows from the table
        df = pd.read_sql(f"select * from `{data['table_name']}` limit 10", con=engine)
        csv_buffer = StringIO()
        df.to_csv(csv_buffer, sep="|", index=False)
        sample_data = csv_buffer.getvalue()

        # Get the total number of records in the table
        df = pd.read_sql(f"select count(*) from `{data['table_name']}`", con=engine)
        total_data_rows = df.iloc[0, 0] if not df.empty else 0

        # Create the system context for generating questions
        context = {
            "role": "system",
            "content": f"""Create 20 interesting questions that can be answered using SQL queries to generate summary and insights on the dataset described below.
            Return the 20 questions in json format like this : {{"question1": "value1", "question2":"value2",...,"question20":"value20"}})
            Take into account the following points about the data:
          {column_text}
          - The actual data has {total_data_rows} rows, below is just a sample of 10 rows

          ------
          {sample_data}
          """,
        }

        engine.dispose()

        logger.info(f"Questionnaire context created for table '{data['table_name']}'")
        return context

    except Exception as e:
        logger.error(
            f"Failed to create questionnaire context for table '{data['table_name']}': {str(e)}"
        )
        return None


def create_context_for_csv_summary(data, columns_description, csv_faq_text):
    """
    Create a system context for summarizing a CSV dataset.

    Parameters:
    - table_name: The name of the table to be summarized.
    - columns_description: A list of dictionaries with column names and descriptions.
    - csv_faq_text: Frequently asked questions about the CSV dataset.

    Returns:
    - A dictionary representing the system context.
    """
    try:
        engine = create_engine(data["DB_URI"], echo=False)

        # Build the column description text
        length_of_columns = len(columns_description)
        column_text = ""
        count = 1
        for column in columns_description:
            column_text += f" - {column['name']} {column['description']}"
            if count != length_of_columns:
                column_text += "\n"
            count += 1

        # Fetch a sample of 10 rows from the table
        df = pd.read_sql(f"select * from `{data['table_name']}` limit 10", con=engine)
        csv_buffer = StringIO()
        df.to_csv(csv_buffer, sep="|", index=False)
        sample_data = csv_buffer.getvalue()

        # Get the total number of records in the table
        df = pd.read_sql(f"select count(*) from `{data['table_name']}`", con=engine)
        total_data_rows = df.iloc[0, 0] if not df.empty else 0

        # Create the system context for generating a summary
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

        engine.dispose()

        logger.info(f"Summary context created for table '{data['table_name']}'")
        return context

    except Exception as e:
        logger.error(
            f"Failed to create summary context for table '{data['table_name']}': {str(e)}"
        )
        return None
