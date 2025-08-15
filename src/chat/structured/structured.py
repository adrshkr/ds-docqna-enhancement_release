import os
import traceback
from datetime import datetime, date
import time
import json
import numpy as np
import pandas as pd
import logging
import copy
from typing import Annotated, Literal, Sequence, Dict, Union
from typing_extensions import TypedDict
from typing import List, Optional, Tuple
import pprint
from openai import OpenAI, RateLimitError
import math
from pandasql import sqldf
from sqlalchemy import text, create_engine
from langgraph.graph import END, StateGraph
import asyncio
from concurrent.futures import ThreadPoolExecutor
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
import sqlalchemy

from src.app_constants import DB, STRUCTURED, EXCEL, SNOWFLAKE
from src.app_utils import chat_with_gpt, StructuredRecordLimitError, async_chat_with_gpt, get_annotation_limit, \
  chat_with_model, async_chat_with_model
from src.chat.structured.models import Action, Action_Details, Action_Type, AgentState, Data_Source_Type, OutputEntry,DBDetails

logger = logging.getLogger(__name__)


def get_db_hash(db_connection_details: DBDetails) -> str:
  """
  Generates a hash for the database connection details.
  This is used to identify the database connection in the agent state.
  """
  db_hash = f"{db_connection_details['db_type']}_{db_connection_details['host']}_{db_connection_details['port']}_{db_connection_details['database']}"
  if db_connection_details.get('schema'):
    db_hash += f"_{db_connection_details['schema']}"
  if db_connection_details.get('warehouse'):
    db_hash += f"_{db_connection_details['warehouse']}"
  if db_connection_details.get('role'):
    db_hash += f"_{db_connection_details['role']}"

  return db_hash


##-----------------------------

def create_connection(db_uri) -> Union[sqlalchemy.engine.Engine, None]:
  """ Creates a connection to the database
       If only `db_details` is provided, assumes data is uploaded on internal db, thus returns same engine.
    If `internal_db_details` and `external_db_details` are provided, creates a connection to the internal db as well as external db.
    Args:
        is_programmatic: Boolean indicating if the connection is programmatic.
        db_details (DBDetails): Dictionary containing database connection details.
        internal_db_details(DBDetails): Dictionary containing internal database connection details.
        external_db_details(DBDetails): Dictionary containing external database connection details.
    Returns:
        Tuple[Engine, Engine]: SQLAlchemy engine for internal and external database connection respectively.
    """

  # account parameter renamed to role since sqlalchemy documentation uses parameter `account_name` for `host`

  # def get_db_engine(db_type, host, port, database, user, password, schema=None, warehouse=None,
  #                   account=None) -> sqlalchemy.engine.Engine:
  #   """
  #   Returns a SQLAlchemy engine based on the database type and connection details.
  #   """
  #   if password is not None:
  #     import urllib.parse as urlparse
  #     password = urlparse.quote(password)
  #
  #   if "sql" in db_type.lower():
  #     engine = create_engine(f'mysql+pymysql://{user}:{password}@{host}:{port}/{database}')
  #
  #   elif "snowflake" in db_type.lower():
  #     missing = [name for name, value in [("schema", schema), ("warehouse", warehouse), ("account", account)] if
  #                value is None]
  #     # 'snowflake://<user_login_name>:<password>@<account_name>/<database_name>/<schema_name>?warehouse=<warehouse_name>&role=<role_name>'
  #
  #     if missing:
  #       raise ValueError(f"For Snowflake, the following arguments must be provided: {', '.join(missing)}.")
  #     conn_url = f'snowflake://{user}:{password}@{account}/{database}/{schema}?warehouse={warehouse}'
  #     engine = create_engine(conn_url)
  #     # we cannot use `snowflake.connector.connect` directly with SQLAlchemy, and SQLAlchemy is required for pd.read_sql
  #
  #   else:
  #     raise NotImplementedError(f"Database type '{db_type}' is not supported for programmatic connections.")
  #
  #   return engine

  # Create the engine based on the provided db_details

  try:
    # if db_connection_details["is_programmatic"]:
    #   ## Only for Excel, Csv datasource, as it's a internal database
    #   return create_engine(os.getenv('DB_URI'))
    # else:
    #   db_engine = get_db_engine(
    #     db_type=db_connection_details['db_type'],
    #     host=db_connection_details['host'],
    #     port=db_connection_details['port'],
    #     database=db_connection_details['database'],
    #     user=db_connection_details['user'],
    #     password=db_connection_details['password'],
    #     schema=db_connection_details.get('schema'),
    #     warehouse=db_connection_details.get('warehouse'),
    #     account=db_connection_details.get('account')
    #   )
      return create_engine(db_uri)

  except Exception as e:
    print(f"Error creating database connection: {e}")
    raise e


def process_single_source(
        user_source, engine, system_prompt_str, user_query_str, model_type, api_key
):
  """
  Processes a single user_source: fetches schema, sample data, calls LLM asynchronously.

  Returns a tuple: (user_source_if_relevant_or_None, input_tokens, output_tokens)
  """
  messages = [SystemMessage(content=system_prompt_str)]
  external_engine = engine  # Default to internal engine if no connection details provided
  data_schema_list_internal = None
  if user_source.get('source_db_uri') is not None:
    source_db_uri = user_source['source_db_uri']
    external_engine = create_connection(source_db_uri)

  try:
    print(f"Process Single Source {user_source}")
    query_schema_for_source = None
    if user_source.get("filetype")== DB and user_source.get('extid') is not None:
      query_schema_for_source = f"SELECT column_descriptions FROM db_manager WHERE id = {user_source['extid']}"
    elif user_source.get("filetype")== STRUCTURED and user_source.get('extid') is not None:
      query_schema_for_source = f"SELECT column_descriptions FROM csv_file_manager WHERE id = {user_source['extid']}"
    elif user_source.get('filetype') == EXCEL and user_source.get('extid') is not None:
      query_schema_for_source = f"SELECT column_descriptions FROM excel_file_manager WHERE id = {user_source['extid']}"
    else:
      print(f"Async: No schema query available for {user_source.get('displayname')}, skipping schema extraction.")

    if query_schema_for_source:
      result_df_schema = pd.read_sql(query_schema_for_source, engine)  # schema to be extracted from internal db

      if not result_df_schema.empty and 'column_descriptions' in result_df_schema.columns:
        schema_str = result_df_schema['column_descriptions'].iloc[0]
        if isinstance(schema_str, str) and schema_str.strip():
          try:
            evaluated_schema = eval(schema_str)
            if isinstance(evaluated_schema, list):
              data_schema_list_internal = evaluated_schema
          except Exception as eval_e:
            print(f"Async: Error eval-ing schema for {user_source.get('displayname')}: {eval_e}")

  except Exception as e_schema:
    print(f"Async: Error loading schema for {user_source.get('displayname')}: {e_schema}")

  sample_query_str=''
  schema_text_internal=''
  try:
    sample_query_str = f"SELECT * FROM `{user_source['tablename']}` ORDER BY RAND() LIMIT 10;"
    if user_source.get("db_type", "") == SNOWFLAKE:
      sample_query_str = f"SELECT * FROM {user_source['tablename']} ORDER BY RANDOM() LIMIT 10;"
    # Pass pd.read_sql and its arguments to the executor
    sample_result_df = pd.read_sql(sample_query_str, external_engine)
    # print("SQL DONE")
    print(f"PROCESSING SOURCE: {user_source.get('displayname', 'N/A')}\t:\t{data_schema_list_internal}", )
    # print(data_schema_list_internal)

    temp_schema_text = ""
    for col_spec in data_schema_list_internal:
      col_name = col_spec.get('name')
      col_desc = col_spec.get('description', '')
      if col_name and col_name in sample_result_df.columns:  # Ensure column exists in sample
        examples = ", ".join([str(item) for item in sample_result_df[col_name].dropna().to_list()])
        temp_schema_text += f"{col_name} | {col_desc} | Example data: {examples}\n"
      elif col_name:
        temp_schema_text += f"{col_name} | {col_desc} | Example data: Not available in sample\n"
    if temp_schema_text.strip():
      schema_text_internal = temp_schema_text

  except Exception as e_sample:
    print(sample_query_str)
    print(f"Async: Error fetching/processing sample data for {user_source.get('displayname')}: {e_sample}")

  schema_prompt_content = f"""
  Here is the schema description of the data source named `{user_source.get('displayname', 'N/A')}`.
  A random sample of up to 10 rows might be provided along with column descriptions.
  Keep in mind that these are just a sample and may not represent the entire data.

  Read it as - `column_name | column_description | Example data (if available)`:
  ```
  {schema_text_internal}
  ```
  """
  messages.append(HumanMessage(content=schema_prompt_content))

  if external_engine != engine:  # If external engine is different, fetch sample data from it
    external_engine.dispose()  # Dispose of the external engine connection if it was created

  try:

    _, response, in_tokens, out_tokens = chat_with_model(
      model_type, api_key, messages=messages,
      temperature=0, max_tokens=512,
    )

    response = response.replace("```json", "").replace("```", "").strip()
    response = json.loads(response)

    print(f"File name: {user_source['displayname']}: {response['reason']}")

    if response['relevant'].lower() == 'yes':
      return user_source, in_tokens, out_tokens
    else:
      return None, in_tokens, out_tokens

  except Exception as e:
    print(f"Async: LLM call error for {user_source.get('displayname')}: {e}")
    return None, 0, 0

##-----------------------------

def shortlist_user_sources(user_query, user_sources, model_type, api_key):
  """
  Shortlists user sources: orchestrates the process of shortlisting user_sources
  Returns a list of shortlisted user sources: (list_of_shortlisted_sources, input_tokens, output_tokens)
  """

  print(user_query)
  shortlisted_user_sources_final = []
  system_prompt_content = f"""
    You are a helpful assistant for 'Research and Analysis'
    Your role is to help users get answers to queries by gathering, analyzing, and summarizing information across various data sources provided by them.

    Next, you will be shown the data sources with their summary/schema, one by one.
    You will then need to determine if the provided data source appears relevant for answering the following query or not
    ```
    {user_query}
    ```

    IMPORTANT GUIDELINES
    1. Take note of both the name and the schema description of the data source.
    2. The data-source is to be considered relevant even if just the name of the source or name of a single column appears relevant for answering the query or not.
    3. Sometimes, based on the summary you might feel that data need not directly have the phrase giving out the answer. But it may still be relevant if you think you get to the required answer by reviewing the data and extracting relevant insights
    4. Sometimes, queries may involve triangulating of information from multiple files. In that case, we will need to identify all those files, one by one

    If a file appears to be relevant for answering the query (completely or in part), return a JSON without any extra verbiage of the following format:
    {{
      "relevant": "YES" or "NO",
      "reason": "reason why it is relevant or not relevant"
    }}
    """

  total_input_tokens = 0
  total_output_tokens = 0

  #COMMON DB connection
  engine = create_connection(os.getenv('DB_URI'))

  all_results = []
  if user_sources:
    num_workers = min(len(user_sources), 20)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
      futures = []
      for source_item in user_sources:
        futures.append(executor.submit(
          process_single_source,
          source_item,
          engine,
          system_prompt_content,
          user_query,
          model_type,
          api_key
        ))

      for future in futures:
        try:
          all_results.append(future.result())
        except Exception as e_future:
          print(f"A thread for source processing raised an exception: {e_future}")
          all_results.append((None, 0, 0))

  # Process results
  for result_item in all_results:
    if result_item is not None:  # Should always be a tuple now
      relevant_user_source, in_tokens_item, out_tokens_item = result_item
      total_input_tokens += in_tokens_item
      total_output_tokens += out_tokens_item
      if relevant_user_source:
        shortlisted_user_sources_final.append(relevant_user_source)

  if engine:
    engine.dispose()

  return shortlisted_user_sources_final, total_input_tokens, total_output_tokens


##-----------------------------

def prepare_initial_message_thread(user_query, user_sources, model_type, api_key):
  """
  Attempts to prepare an initial list of messages for the LLM (agent) with initial context about task, tools available and files provided

  Args:
      user_query (str): the query asked by the user
      user_sources (List): the data sources provided by the user from where the answer needs to be searched and returned

  Returns:
      messages (List): A list of messages with initial context about task, tools available and files provided
  """
  engine = create_connection(os.getenv('DB_URI'))
  ext_engine = None
  # Define system context message, with details around the task as well as tools available
  messages = [
    SystemMessage(content=f"""
      You are a helpful assistant for 'Research and Analysis'
      Your role is to help users get answers to queries by gathering, analyzing, and summarizing information across various data sources provided by them.

      These data sources can be of the following types
      1. UNSTRUCTURED_TEXT - PDFs, DOCx, TXTs, etc. These documents would be parsed and stored as small chunks of text
      2. STRUCTURED_TABLE - CSVs or Relational DB Tables. CSVs are also parsed and stored as tables in a relational database, with the same name as that of the CSV file

      Besides the above two data source types, there is a third type
      3. STRUCTURED_TABLE_TEMPORARY - Any intermediate data (derived from structured or unstructured data sources) that is created/acquired in the process of answering the user query. Stored as a table as data is acquired.

      You will next be guided (step by step) on how you need to go about answering queries
      Follow the instructions at each step carefully and carry them out to the best of your ability
      """
                  ),
    HumanMessage(content=f"""
      To start with, here's the query from the user
      ```
      {user_query}
      ```

      Next up is a list of data sources provided by the user, to be presented one by one
      For each data source, you will be shown a relevant summary (or data schema description) and sample data
      """
                 )
  ]

  if len(user_sources) > 0:
    # Describe the shortlisted user_sources
    for i, user_source in enumerate(user_sources):
      # Create connection object
      source_connection_details = user_source.get('source_db_uri')
      ext_engine = create_connection(source_connection_details)
      data_description=''
      data_schema=None
      sample_data_dict_string=''
      try:
        query=None
        # load data schema
        if user_source['filetype'] == STRUCTURED:
          query = f"select column_descriptions from csv_file_manager where id = {user_source['extid']}"
        elif user_source['filetype'] == EXCEL:
          query = f"select column_descriptions from excel_file_manager where id = {user_source['extid']}"
        elif user_source['filetype'] == DB and user_source.get('extid') is not None:
          query = f"SELECT column_descriptions FROM db_manager WHERE id = {user_source['extid']}"

        start = time.time()
        result = pd.read_sql(query, con=engine)
        data_schema = eval(result['column_descriptions'][0])
        print(f"Data schema loaded in {time.time() - start} seconds")

        # load data description
        query=''
        if user_source['filetype'] == STRUCTURED:
          query = f"select description from csv_file_manager where id = {user_source['extid']}"
        elif user_source['filetype'] == EXCEL:
          query = f"select description from excel_file_manager where id = {user_source['extid']}"
        elif user_source['filetype'] == DB:
          query = f"select description from db_manager where id = {user_source['extid']}"

        result = pd.read_sql(query, con=engine)
        data_description = result['description'][0]
        print(f"Column description loaded in {time.time() - start} seconds")

      except Exception as e:
        print(f"An error occured while loading data schema for file {user_source['displayname']}: {e}")

      try:
        # Load sample data
        query_sample = f"select * from `{user_source['tablename']}` ORDER BY RAND() limit 10"
        if user_source.get("db_type") == SNOWFLAKE:
          query_sample = f"select * from {user_source['tablename']} ORDER BY RANDOM() limit 10"
        sample_data_df = pd.read_sql(query_sample, con=ext_engine)
        print(f"Sample data loaded in {time.time() - start} seconds")
        # Create a serializable version of the sample data
        serializable_sample_data = []
        if not sample_data_df.empty:
          for record in sample_data_df.to_dict(orient='records'):
            serializable_record = {}
            for key, value in record.items():
              for key, value in record.items():
                if isinstance(value, pd.Timestamp):  # Pandas Timestamp
                  serializable_record[key] = value.isoformat()
                elif isinstance(value, datetime):  # Python native datetime
                  serializable_record[key] = value.isoformat()
                elif isinstance(value, date):  # Python native date
                  serializable_record[key] = value.isoformat()
                elif isinstance(value, float) and math.isnan(value):  # NaN floats
                  serializable_record[key] = None
                elif pd.isna(value):  # General Pandas NA (includes NaT for datetimes)
                  serializable_record[key] = None
                else:
                  serializable_record[key] = value
            serializable_sample_data.append(serializable_record)

          # Convert the list of serializable records to the desired dict format for JSON dump
          # If you want orient='list' for json.dumps:
          sample_data_dict_for_json = pd.DataFrame(serializable_sample_data).to_dict(orient='list')
          sample_data_dict_string = json.dumps(sample_data_dict_for_json, indent=4)
        else:
          sample_data_dict_string = "No sample data rows found."

      except Exception as e:
        print(f"An error occured while loading sample data for file {user_source['displayname']}: {e}")

      # convert schema from json to delimiter based string
      schema_text = ""
      for col in data_schema:
        schema_text += f"{col['name']} | {col['description']}\n"

      # append schema as prompt to the message thread
      schema_prompt = f"""
      Here is the description (including schema details) the data source #{i} - `{user_source['tablename']}`.
      General description:
      ```
      {data_description}
      ```

      Schema details; Read it as - `column_name | column_description`:
      ```
      {schema_text}
      ```
      """
      messages.append(HumanMessage(content=schema_prompt))

      # append sample data as prompt to the message thread
      sample_data_prompt = f"""
      And here are some sample rows from the above data source.
      Use them to get an idea about the data and ACCORDINGLY DECIDE THE TOOLS to be used.
      ```
      {sample_data_dict_string}
      ```
      """
      messages.append(HumanMessage(content=sample_data_prompt))

    question_prompt = """Based on the query and the data description, answer the following questions:

    1. What are the different raw/derived metrics you need to answer the query? Be very specific about the metrics, especially if they have to be derived as well.
    2. ⁠Do you think you can get all of the above metrics via a single SQL task with one or more CTEs… Or will you need to do break it down into more steps? As far as possible you should do the former unless you need to annotate some textual fields.

    Answer both the questions in a concise and complete manner without extra verbiage.
    """
    messages.append(HumanMessage(content=question_prompt))

    output_messages, response, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                             max_tokens=4096, model_type=model_type,
                                                                             api_key=api_key)
    print(f"LLM call took {time.time() - start} seconds")
    print(f"Answer to questions: {response}")

    messages.append(AIMessage(content=response))

    # Describe the different tools available to the agent
    tool_descriptions_prompt = """
    1. query_data: To acquire some data from a particular data source (UNSTRUCTURED_TEXT or STRUCTURED_TABLE or STRUCTURED_TABLE_TEMPORARY) using search queries or SQL queries. Any mathematical aggregation/calculations required to answer the query must be done by SQL querying on raw or intermediate tables. SQL queries should be optimised to filter as well as aggregate data to the right level upfront. So create the most efficient query operation using one or more CTEs if required.
    2. annotate_data: To review the acquired or the raw data queried (record by record) and annotate it with one or more fields. This can be used for more investigating/assessing the queried data in a more nuanced way and then tagging it with Yes/No or different labels/categories. Use this when the user asks something which is qualitative and cannot be applied as a filter due to no explicit presence as a column/or its values. This should ONLY be used wrt text fields, since numeric/integer fields can be easily inspected/manipulated/summarised using mathematical operations in tool query_data.
    3. summarise_answer: To go through the final data and create the final response. To be executed once required data has been acquired and if required, annotated. Should not be used to perform mathematical operations/calculations using the acquired data, use only to report the final answer using final data which has all the computations and aggregations done beforehand. Try to do this action in one step unless it is very essential.

    Besides the above tools, there's also a fourth one
    4. __end__: To end the execution when
    --- the goal has been accomplished (i.e. final response done)
    --- or the data sources provided by the user are not relevant
    --- or we are not able to acquire the right intermediate data even though the data sources looked relevant
    """

    # Generate plan of action
    plan_generation_prompt = f"""
    Now, based on the schema and sample-data provided above, generate a plan of action to answer the user query
    The plan of action needs to clearly specify what tool will be invoked at each step, along with a reason for the same

    One important guideline is DO NOT generate an invalid plan. A plan is invalid when the tool summary_answer is required to perform any calculation or mathematical operations on the acquired data as part of its assigned task.
    A valid plan is one which performs all the necessary calculations, computations using query_data tool by SQL on raw or intermediate tables even if it takes one extra step.

    You will have the following tools at your disposal, that you can use to answer the user-query. Use only these tools.
    ```
    {tool_descriptions_prompt}
    ```

    And here is the user query, provided once again for your reference.
    ```
    {user_query}
    ```

    -- Return the plan as a VALID list (i.e. enclosed within square brackets []) of JSONs. Each JSON in the list of JSONs returned must have the following keys:
    ---- 'tool_name': Contains the name of the tool to be executed at that step of the route. Clearly mention the name of the tool without any error as a string, enclosed within double quotes.
    ---- 'reason': Contains the reason for the execution of the tool. Briefly explain how that tool is to be used. Give it as a string enclosed within double quotes.
    ------ If the tool is `query_data`, clearly specify what operations are required to be performed for example, joins, groupings or calculations, etc Try to aggregate data upfront if required using one or more CTEs.
    ------ If the tool is `annotate_data`, clearly specify what annotations are required to be performed. Annotations for different columns in the same file need to be done in different steps. Annotations is required only for text fields
    ------ If the tool is `summarise_answer`, clearly specify what data is to be summarised and how it is to be performed.
    ---- DO NOT return any other extra text or information in the above json

    IMPORTANT GUIDELINES for creating the plan
    -- The order in which tools are planned to be invoked must be logical, which can be followed step-by-step to accurately answer the given user-query based on the provided data sources.
    -- The tools 'query_data' and 'annotate_data' can be invoked on multiple files. Thus if it is required to acquire or annotate multiple files, it can be done in a single step. The details of how to invoke are different and will be covered later
    -- The tool 'summarise_answer' should ideally be done on a single one file. So if there are multiple datasets, they should be integrated/joined using query_data first before invoking summarisation. Should not be used to perform mathematical operations/calculations using the acquired data.
    -- The tool 'summarise_answer' should not perform any mathematical calculation and therefore any calculation must not be there in it's 'reason'. Any calculation must be done using tool 'query_data' only.
    -- If the files can't be integrated/joined, they may be provided directly to the tool 'summarise_answer' as multiple data sources
    -- If there are multiple datasets over which summarisation needs to be done, integrate the data before invoking this tool by invoking the `query_data` tool.
    -- While creating the plan, ignore any mention of 'creating charts/visualisation' in the query. That will be done separately once we have the answer and the final data
    -- A valid plan must have `__end__` as their last step.

    Finally, here are some examples of how a typical execution might look like
      1. 'query_data' --> 'summarise_answer' --> '__end__' : this is the simplest case when the acquired data is ready to be summarised in one go
      2. 'query_data' --> 'annotate_data' --> 'query_data' --> 'summarise_answer' --> '__end__' : a slightly more complex case when the acquired data needs to be inspected (Say if a certain condition is met or not) and then annotated with different lables then again acquired to count the no. of cases with the required label and finally sent for summarising
      3. 'query_data' --> 'annotate_data' --> 'query_data' --> 'annotate_data' --> 'query_data' --> 'summarise_answer' --> '__end__' : an even more complex case where the data needs to be first queried and then marked as per some condition, then checked against the marked condition, then marked again, and then queried and sent for summarisation.

    These are just some example cases. You may have more complex cases
    Logically decide a route for the same. DO NOT go into longer, more complex routes unless required like in the cases where performing a calculation like averaging or percentage representaion is required, for these operation, you have to use tool 'query_data' and perform using SQL, if one extra step is required then let it be so.
    While using query_data, try to filter and summarise the data to the right level as much as possible
    """
    messages.append(HumanMessage(plan_generation_prompt))

  else:
    messages.append(HumanMessage(
      content=f"It appears that none of the data sources provided by the user were relevant for answering the query"))
    messages.append(AIMessage(content="[{'tool_name': '__end__', 'reason': 'No relevant sources found'}]"))

  # Close connection objects
  engine.dispose()
  if ext_engine: ext_engine.dispose()

  return messages

##-----------------------------

def agent(state: AgentState):
  total_input_tokens = 0
  total_output_tokens = 0

  # Get details from current state
  current_messages_history = state['messages']  # Full history up to this point
  actions_history = state['actions']  # List of past structured actions

  # if len(actions_history) > 0:
  #   print(actions_history[-1])
  print(state['output'])

  if not state['remaining_steps']:
    # This case should ideally be handled by select_next_action routing to END
    # or the plan always having an __end__ step.
    # If remaining_steps is empty, it means the plan is done or something went wrong with plan management.
    print("Agent called with no remaining steps. Defaulting to END.")
    action_to_append = {
      'action_num': len(actions_history) + 1,
      'action_type': Action_Type.END,
      'action_details': [{"instruction": "No more steps in plan.", "target_data_sources": []}]
    }
    actions_history.append(action_to_append)

    updated_state = copy.deepcopy(state)
    updated_state['actions'] = actions_history
    # No LLM call, so token usage doesn't change for this specific agent turn
    return updated_state

  next_tool_in_plan = state['remaining_steps'][-1]['tool_name']
  next_tool_reason_from_plan = state['remaining_steps'][-1]['reason']
  model_type = state['model_type']
  api_key = state['api_key']

  # --- Enhanced Context about last created data ---
  last_created_data_info_for_prompt = ""
  if state.get('output'):  # 'output' is the list of OutputEntry
    for entry in reversed(state['output']):
      if entry.get('output') and \
              entry['output'].get('data_extracted_name') and \
              isinstance(entry['output'].get('status', ''), str) and \
              "$$FAILED$$" not in entry['output'].get('status', '').upper() and \
              entry['output'].get('data') is not None:  # Check if data was actually produced

        last_data_name = entry['output']['data_extracted_name']

        last_created_data_info_for_prompt = f"""
  IMPORTANT CONTEXT FROM PREVIOUS STEP:
  The most recent data processing step successfully produced an intermediate dataset.
  This dataset is now available as a `STRUCTURED_TABLE_TEMPORARY` under the unique name: `{last_data_name}`.

  If the current tool ('{next_tool_in_plan}') needs to use the output of the immediately preceding data generation step,
  you MUST use `{last_data_name}` as the `source_name` and `STRUCTURED_TABLE_TEMPORARY` as the `source_type` in the `target_data_sources`.
  Do NOT use original table names for this intermediate data.

  If the current tool is summary_answer, it may need to use multiple outputs of previous data generation steps, hence according to what the
  query needs, use the appropriate table names and source types in the `target_data_sources`.

  """
        break
  # --- End Enhanced Context ---

  # Create tool specific instruction prompts
  query_prompt_text = "For the tool `query_data` the instruction needs to be a valid SQL or Snowflake query, with CTEs for multi-step calculations. For `STRUCTURED_TABLE` sources, use their original `tablename` (often a UUID). For `STRUCTURED_TABLE_TEMPORARY` sources, you MUST use the `data_extracted_name` provided in the 'IMPORTANT CONTEXT' section if you are referencing data from a previous step. All table names and field names in the SQL query should be within `` if they are original DB tables."
  annotate_prompt_text = "For the tool `annotate_data` the instruction needs to be a relevant annotation task for a language AI model... Ensure the `target_data_sources` refers to a `STRUCTURED_TABLE_TEMPORARY` using its `data_extracted_name` (provided in 'IMPORTANT CONTEXT')."
  summarise_prompt_text = "For the tool `summarise_answer` the instruction needs to be a relevant task (not calculative in nature) for a language AI model... Ensure the `target_data_sources` refers to the correct `STRUCTURED_TABLE_TEMPORARY` (using its `data_extracted_name` from 'IMPORTANT CONTEXT') and/or original `STRUCTURED_TABLE`s (using their `tablename`)."

  instruction_prompt_content = ""
  if next_tool_in_plan == Action_Type.QUERY:
    instruction_prompt_content = query_prompt_text
  elif next_tool_in_plan == Action_Type.ANNOTATE:
    instruction_prompt_content = annotate_prompt_text
  elif next_tool_in_plan == Action_Type.SUMMARISE:
    instruction_prompt_content = summarise_prompt_text

  # Create tool specific action guidelines prompts
  guidelines_prompt_content = ""
  if next_tool_in_plan == Action_Type.QUERY:
    guidelines_prompt_content = "1. A single action (SQL query) can be executed on multiple `target_data_sources` (e.g. by joining)...\n2. The job of the query tool should always be to bring data to the right level of conciseness which means that any mathematical calculation (like averaging, percentage calculation) must be performed using this tool...\n3. So come up with the most efficient query operation..."
  elif next_tool_in_plan == Action_Type.ANNOTATE:
    guidelines_prompt_content = "1. A single action can only be executed on a single `target_data_sources` (one `STRUCTURED_TABLE_TEMPORARY`)...\n2. If you need to annotate multiple data sources or columns, create separate action items if the plan requires multiple annotation steps...\n3. Annotation should be done only wrt text fields..."
  elif next_tool_in_plan == Action_Type.SUMMARISE:
    guidelines_prompt_content = "1. A single action can be executed on multiple `target_data_sources` (e.g. reviewing multiple datasets for the final answer)..."

  prompt_for_llm = f"""
  As per your initial plan/route, the next tool that needs to be invoked is: {next_tool_in_plan}
  Reason for this tool (from plan): {next_tool_reason_from_plan}

  {last_created_data_info_for_prompt}

  Return the details on the next action(s) that needs to be executed using the tool '{next_tool_in_plan}'.
  Your response MUST be a single, valid JSON object with the following structure:
  {{
    "action_details": [
      {{
        "instruction": "string: Specific instruction for the tool. {instruction_prompt_content}",
        "target_data_sources": [
          {{
            "source_name": "string: Name of the source. If original, use 'tablename' (e.g., UUID). If intermediate, MUST be the 'data_extracted_name' from 'IMPORTANT CONTEXT'.",
            "source_type": "string: `STRUCTURED_TABLE` or `STRUCTURED_TABLE_TEMPORARY`."
          }}
          // ... more target_data_sources if the tool supports multiple
        ]
      }}
      // ... more action_details if the tool invocation involves multiple distinct operations
    ]
  }}

  IMPORTANT GUIDELINES for actions to be executed using the tool '{next_tool_in_plan}': {guidelines_prompt_content}

  Consider if any previous step returned an empty dataset. If processing an empty dataset doesn't make sense, adjust the `instruction` (e.g., for `summarise_answer`, state no data is available).
  If you determine that no further progress can be made or the goal is met and the next step in the plan is `__end__`, or if the current tool is `__end__`, then for the `__end__` tool, provide an empty list for `action_details` like so: `{{"action_details": []}}`.
  """

  next_action_response_dict = {}
  response_content_from_llm = ""  # To store the raw LLM response string

  if state["retries_remaining"] >= 0:
    messages_for_this_llm_call = list(current_messages_history)  # Use full history
    messages_for_this_llm_call.append(HumanMessage(content=prompt_for_llm))

    _, response_content_from_llm, input_tokens_call, output_tokens_call = chat_with_model(
      model_type=model_type, api_key=api_key, messages=messages_for_this_llm_call,
      temperature=0, max_tokens=2000
    )
    total_input_tokens += input_tokens_call
    total_output_tokens += output_tokens_call

    response_content_clean = response_content_from_llm.replace("```json", "").replace("```", "").strip()
    try:
      next_action_response_dict = json.loads(response_content_clean)
    except json.JSONDecodeError:
      print(f"Agent LLM response was not valid JSON: {response_content_clean}")
      next_action_response_dict = {}

    # Retry loop for JSON structure / required keys
    parsing_retry_count = 0
    max_parsing_retries = 1  # Limit local retries for parsing before giving up this agent turn

    while (not isinstance(next_action_response_dict, dict) or \
           next_action_response_dict.get("action_details") is None or \
           not isinstance(next_action_response_dict.get("action_details"), list)) and \
            parsing_retry_count < max_parsing_retries and \
            state["retries_remaining"] > 0:  # Check global retries too

      parsing_retry_count += 1
      # No state["retries_remaining"] decrement here, as that's for overall tool failures

      print(
        f"Retrying agent LLM call due to invalid action JSON structure. Attempt {parsing_retry_count} for this agent turn.")

      messages_for_retry_llm_call = list(messages_for_this_llm_call)  # Original prompt messages
      messages_for_retry_llm_call.append(AIMessage(content=response_content_from_llm))  # Add the bad AI response
      messages_for_retry_llm_call.append(HumanMessage(
        content="The previous JSON response was malformed or missing the 'action_details' key as a list. Please try again, ensuring a single valid JSON object with an 'action_details' key whose value is a list of objects. Each object in 'action_details' must have 'instruction' (string) and 'target_data_sources' (list of objects)."))

      _, response_content_from_llm, input_tokens_call, output_tokens_call = chat_with_model(
        model_type=model_type, api_key=api_key, messages=messages_for_retry_llm_call,
        temperature=0, max_tokens=2000
      )
      total_input_tokens += input_tokens_call
      total_output_tokens += output_tokens_call

      response_content_clean = response_content_from_llm.replace("```json", "").replace("```", "").strip()
      try:
        next_action_response_dict = json.loads(response_content_clean)
      except json.JSONDecodeError:
        print(f"Agent LLM response (retry {parsing_retry_count}) still not valid JSON: {response_content_clean}")
        next_action_response_dict = {}

    # Final check after retries for this agent turn
    if not isinstance(next_action_response_dict, dict) or \
            next_action_response_dict.get("action_details") is None or \
            not isinstance(next_action_response_dict.get("action_details"), list):
      print(
        "Agent failed to produce valid 'action_details' after retries for this turn. Defaulting to end current plan step.")
      # To force an __end__ from agent itself if it can't decide:
      next_tool_in_plan = Action_Type.END
      next_action_response_dict = {
        "action_details": [{"instruction": "Agent parsing/logic error.", "target_data_sources": []}]}

  else:  # No global retries remaining
    print("Agent: No global retries remaining. Forcing END.")
    next_tool_in_plan = Action_Type.END
    next_action_response_dict = {
      "action_details": [{"instruction": "Max global retries reached.", "target_data_sources": []}]}

  # Handle if LLM returns a list with a single dict, a common LLM mistake
  if isinstance(next_action_response_dict, list) and len(next_action_response_dict) == 1 and isinstance(
          next_action_response_dict[0], dict):
    next_action_response_dict = next_action_response_dict[0]
  elif not isinstance(next_action_response_dict, dict):  # Catch-all for unexpected types
    print(f"Agent: Final response structure unexpected, forcing END. Response: {next_action_response_dict}")
    next_tool_in_plan = Action_Type.END
    next_action_response_dict = {
      "action_details": [{"instruction": "Agent final response structure error.", "target_data_sources": []}]}

  # Prepare the action to be appended to history
  action_to_append = {
    'action_num': len(actions_history) + 1,
    'action_type': next_tool_in_plan,  # Use the (potentially modified) tool
    'action_details': next_action_response_dict.get('action_details', [])  # Ensure it's a list
  }
  new_actions_history = list(actions_history)
  new_actions_history.append(action_to_append)

  # Update state
  updated_state = copy.deepcopy(state)
  updated_state['current_step_reason'] = next_tool_reason_from_plan
  if updated_state['remaining_steps']:  # Pop only if list is not empty
    updated_state['remaining_steps'].pop()

  updated_messages_history = list(current_messages_history)
  updated_messages_history.append(HumanMessage(content=prompt_for_llm))
  if response_content_from_llm:  # Only if LLM was called
    updated_messages_history.append(AIMessage(content=response_content_from_llm))

  updated_state['messages'] = updated_messages_history
  updated_state['actions'] = new_actions_history

  # Ensure token_tracker and its sub-keys exist before incrementing
  if 'workflow_execution' not in updated_state['token_tracker']:
    updated_state['token_tracker']['workflow_execution'] = {}
  if model_type not in updated_state['token_tracker']['workflow_execution']:
    updated_state['token_tracker']['workflow_execution'][model_type] = {'input_tokens': 0, 'output_tokens': 0}

  updated_state['token_tracker']['workflow_execution'][model_type]['input_tokens'] += total_input_tokens
  updated_state['token_tracker']['workflow_execution'][model_type]['output_tokens'] += total_output_tokens

  return updated_state


## -------------------------------

def select_next_action(state: AgentState):
  """
  This function checks if the agent was able to identify at least one valid action
  That action could be invoking of a tool or ending of the execution
  It processes the last action object suggested the agent to identify the next action type

  Args:
      state (dict): The current graph state

  Returns:
      action (enum): a valid action_type
  """

  next_action = state['actions'][-1]
  next_action_type = next_action['action_type']

  return next_action_type


## -------------------------------

def tool_query_data(state: AgentState):
  action = state['actions'][-1]
  action_details_list = action['action_details']
  agent_output_log = state.get('output', [])

  updated_state = copy.deepcopy(state)
  current_output_log_for_state = updated_state.get('output', [])

  def modify_query_for_snowflake(query):
    """
    Modify the query to be compatible with Snowflake if needed.
    This is a placeholder for any specific modifications required.
    """
    prompt = """You are provided with a SQL query that needs to be modified to be compatible with Snowflake.
        Make the necessary changes to ensure it runs correctly in a Snowflake environment.
        The query is:
        ```
        {query}
        ```
        Return the modified query as a string."""
    messages = [SystemMessage(content="Return your response as a valid JSON with keys 'thinking' and 'response'"),
                HumanMessage(content=prompt.format(query=query))]
    _, response, _, _ = chat_with_model(messages=messages, temperature=0, max_tokens=2000,
                                        model_type=state['model_type'], api_key=state['api_key'])
    query = json.loads(response.replace("```json", "").replace("```sql", "").replace("```", ""))['response']
    return query.strip()

  if not action_details_list:
    no_action_entry = OutputEntry(
      step_no=len(current_output_log_for_state) + 1,
      output={"status": "Skipped - No action details"},
      insight=None
    )
    current_output_log_for_state.append(no_action_entry)
    updated_state['output'] = current_output_log_for_state
    return updated_state

  for action_detail_item in action_details_list:
    llm_sql_instruction = action_detail_item['instruction']
    target_data_sources_info = action_detail_item['target_data_sources']

    step_task_description_log = llm_sql_instruction

    action_result_status = ""
    final_json_data = None
    # final_column_names = None # Not strictly needed here, can get from df if successful
    executed_sql_for_log = llm_sql_instruction  # Default to LLM SQL for logging

    # --- Determine Query Strategy ---
    source_types_in_query = {s['source_type'] for s in target_data_sources_info}
    # Populate each source with its db_connection_details if not already set
    for s in target_data_sources_info:
      if 'source_db_uri' not in s and s['source_type'] == Data_Source_Type.TABLE:
        # search for connection details in state.shortlisted_user_sources
        for user_source in state['shortlisted_user_sources']:
          if user_source['tablename'] == s['source_name']:
            s['source_db_uri'] = user_source.get('source_db_uri')
            s['db_type'] = user_source.get('db_type')
            break

    # Get database connections info and group data sources by databases
    db_connections = {}
    print(f"Tool Query Data target source info : - {target_data_sources_info} ")
    for s in target_data_sources_info:
      if 'source_db_uri' in s:
        db_hash = s['source_db_uri']
        if db_hash not in db_connections:
          db_connections[db_hash] = []
        db_connections[db_hash].append(s)
      else:
        # Default to main connection if not specified
        db_hash = os.getenv('DB_URI')
        if db_hash not in db_connections:
          db_connections[db_hash] = []
        db_connections[db_hash].append(s)

    if len(source_types_in_query) == 1 and Data_Source_Type.TABLE in source_types_in_query:
      executed_sql_for_log = llm_sql_instruction  # We execute LLM's SQL directly
      for db_hash, sources in db_connections.items():
        try:
          start = time.time()
          source_db_uri = sources[0].get('source_db_uri')
          source_db_type = sources[0].get('db_type')
          print(source_db_type)
          # pprint.pprint(source_db_connection_details)
          engine = create_connection(source_db_uri)

          print(f"Created db connection in {time.time() - start} secs..")

          if source_db_type == SNOWFLAKE:
            llm_sql_instruction = modify_query_for_snowflake(llm_sql_instruction)
            # print("Modified SQL Query: ", llm_sql_instruction)
            llm_sql_instruction.replace("`", "")

          if '%' in llm_sql_instruction:
            llm_sql_instruction = llm_sql_instruction.replace('%', '%%')

          queried_df_from_db = pd.read_sql_query(llm_sql_instruction, con=engine)

          # Fill missing values for consistent JSON
          for col_name in queried_df_from_db.columns:
            if queried_df_from_db[col_name].dtype == 'object':
              queried_df_from_db[col_name] = queried_df_from_db[col_name].fillna('')
            elif np.issubdtype(queried_df_from_db[col_name].dtype, np.number):
              queried_df_from_db[col_name] = queried_df_from_db[col_name].astype(float).where(
                queried_df_from_db[col_name].notnull(), None)
            elif np.issubdtype(queried_df_from_db[col_name].dtype, np.datetime64):
              queried_df_from_db[col_name] = queried_df_from_db[col_name].where(queried_df_from_db[col_name].notnull(),
                                                                                None)
              queried_df_from_db[col_name] = queried_df_from_db[col_name].apply(
                lambda x: x.isoformat() if pd.notnull(x) else None)

          final_json_data = queried_df_from_db.to_dict(orient='records')
          action_result_status = "success_external_db"
        except Exception as e:
          action_result_status = f"$$FAILED$$ Error querying external DB: {e}. SQL: {llm_sql_instruction}"
          print(action_result_status)
        finally:
          if engine: engine.dispose()

    else:
      dataframes_for_pandasql_env = {}
      all_sources_loaded_successfully = True
      modified_sql_for_pandasql = llm_sql_instruction  # Start with LLM SQL
      source_load_status_for_log = ""

      for source_info in target_data_sources_info:
        original_name_from_llm = source_info['source_name']
        source_type = source_info['source_type']
        source_db_uri = source_info.get('source_db_uri')
        db_type = source_info.get('db_type')
        clean_df_name_for_env = original_name_from_llm.replace("-", "_").replace("`", "").replace(".csv", "")
        df_to_add = None

        if source_type == Data_Source_Type.TABLE:
          data_db, _, status_db = tool_fetch_from_external_db(original_name_from_llm, source_db_uri, db_type )
          if "$$FAILED$$" in status_db:
            all_sources_loaded_successfully = False
            source_load_status_for_log = status_db
            break
          if data_db: df_to_add = pd.DataFrame(data_db)

        elif source_type == Data_Source_Type.TEMP_TABLE:
          found_in_log = False
          for entry in reversed(agent_output_log):
            if entry['output'] and entry['output'].get('data_extracted_name') == original_name_from_llm:
              if 'data' in entry['output'] and entry['output']['data']:
                df = entry['output']['data']
                df_to_add = pd.DataFrame(df)
                found_in_log = True
                break
          if not found_in_log:
            all_sources_loaded_successfully = False
            source_load_status_for_log = f"$$FAILED$$ Intermediate source '{original_name_from_llm}' not found."
            break
        else:
          all_sources_loaded_successfully = False
          source_load_status_for_log = f"$$FAILED$$ Unsupported source type '{source_type}' for '{original_name_from_llm}'."
          break

        if df_to_add is not None:
          dataframes_for_pandasql_env[clean_df_name_for_env] = df_to_add
          modified_sql_for_pandasql = modified_sql_for_pandasql.replace(f"`{original_name_from_llm}`",
                                                                        clean_df_name_for_env)
          modified_sql_for_pandasql = modified_sql_for_pandasql.replace(original_name_from_llm, clean_df_name_for_env)
        else:  # df_to_add is None
          if not (source_load_status_for_log and "$$FAILED$$" in source_load_status_for_log):
            source_load_status_for_log = f"$$WARNING$$ Source '{original_name_from_llm}' yielded no data."
          all_sources_loaded_successfully = False
          break

      executed_sql_for_log = modified_sql_for_pandasql
      if all_sources_loaded_successfully:
        start = time.time()
        final_json_data, _, action_result_status = tool_execute_pandasql_query(
          modified_sql_for_pandasql,
          dataframes_for_pandasql_env
        )
        print(f"tool_execute_pandasql_query executed in {time.time() - start} secs..")

      else:
        action_result_status = source_load_status_for_log

    # --- Common logic for handling result and logging ---
    updated_state['messages'].append(HumanMessage(content=action_result_status))

    output_content_for_log_entry = {
      "status": action_result_status,
      "data_extracted_name": None,
      "data": None
    }
    entry_description_prefix = "tool_query_data"

    if "$$FAILED$$" in action_result_status:
      updated_state['retries_remaining'] -= 1
      entry_description_prefix = "tool_query_data_failed"
      if updated_state['retries_remaining'] >= 0:
        add_step = {'tool_name': Action_Type.QUERY, 'reason': "Previous query op failed. Retrying."}
      else:
        add_step = {'tool_name': Action_Type.END, 'reason': "Query op failed after max retries."}
        updated_state['final_response'] = "Answer generation failed: query error."
      updated_state['remaining_steps'].append(add_step)

      output_entry = OutputEntry(
        step_no=len(current_output_log_for_state) + 1,
        planned_action=updated_state['current_step_reason'],
        executed_action={"action": llm_sql_instruction, "action_type": "SQL_QUERY"},
        output=output_content_for_log_entry,
        insight=None
      )
      current_output_log_for_state.append(output_entry)
      updated_state['output'] = current_output_log_for_state
      return updated_state
    else:  # Success
      if updated_state['retries_remaining'] < updated_state['max_retries']:
        updated_state['retries_remaining'] += 1

      data_id = str(time.time()).replace('.', '_')
      new_data_extracted_name = f"query_data_{data_id}".replace("-", "_")
      output_content_for_log_entry["data_extracted_name"] = new_data_extracted_name
      output_content_for_log_entry["data"] = final_json_data

      if final_json_data is not None and final_json_data == []:
        output_content_for_log_entry[
          "status"] = f"Received empty dataset (Zero records). Result name: {new_data_extracted_name}"
      elif final_json_data is not None:
        output_content_for_log_entry["status"] = f"Successfully queried data. Result name: {new_data_extracted_name}."

      output_entry = OutputEntry(
        step_no=len(current_output_log_for_state) + 1,
        planned_action=updated_state['current_step_reason'],
        executed_action={"action": llm_sql_instruction, "action_type": "SQL_QUERY"},
        output=output_content_for_log_entry,
      )
      current_output_log_for_state.append(output_entry)

  updated_state['output'] = current_output_log_for_state
  return updated_state


## -------------------------------

def tool_fetch_from_external_db(
        source_name_in_db: str,
        source_db_uri: dict,
        db_type:str
) -> tuple[Optional[str], Optional[List[str]], str]:
  """Fetches a single table from the external database."""
  try:
    engine = create_connection(source_db_uri)
    # source_name_in_db is assumed to be the correct table name
    query = f"SELECT * FROM `{source_name_in_db}`"
    if db_type == SNOWFLAKE:
      query = query.replace("`", "")
    df = pd.read_sql_query(query, con=engine)
    column_names = df.columns.tolist()

    # Fill missing values for consistent JSON serialization
    for col_name in df.columns:
      if df[col_name].dtype == 'object':
        df[col_name] = df[col_name].fillna('')
      elif np.issubdtype(df[col_name].dtype, np.number):
        df[col_name] = df[col_name].astype(float).where(df[col_name].notnull(), None)
      elif np.issubdtype(df[col_name].dtype, np.datetime64):
        df[col_name] = df[col_name].where(df[col_name].notnull(), None)
        df[col_name] = df[col_name].apply(lambda x: x.isoformat() if pd.notnull(x) else None)

    data_list = df.to_dict(orient='records')
    return data_list, column_names, "success"

  except Exception as e:
    error_message = f"$$FAILED$$ Could not load table '{source_name_in_db}' from database: {e}"
    print(error_message)
    return None, None, error_message
  finally:
    if engine: engine.dispose()


##-----------------------------

def tool_execute_pandasql_query(
        sql_instruction: str,
        dataframes_env: Dict[str, pd.DataFrame]  # Dict of { 'clean_name': DataFrame }
) -> tuple[Optional[str], Optional[List[str]], str]:  # (json_data, column_names, status)
  """Executes a pandasql query on a given environment of DataFrames."""
  try:
    # Ensure table names in sql_instruction match keys in dataframes_env
    queried_df = sqldf(sql_instruction, env=dataframes_env)

    if queried_df is None:
      return None, None, "$$FAILED$$ pandasql query returned None. SQL: " + sql_instruction

    column_names = queried_df.columns.tolist()

    # Fill missing values
    for col_name in queried_df.columns:
      if queried_df[col_name].dtype == 'object':
        queried_df[col_name] = queried_df[col_name].fillna('')
      elif np.issubdtype(queried_df[col_name].dtype, np.number):
        queried_df[col_name] = queried_df[col_name].astype(float).where(queried_df[col_name].notnull(), None)
      elif np.issubdtype(queried_df[col_name].dtype, np.datetime64):
        queried_df[col_name] = queried_df[col_name].where(queried_df[col_name].notnull(), None)
        queried_df[col_name] = queried_df[col_name].apply(lambda x: x.isoformat() if pd.notnull(x) else None)

    data_list = queried_df.to_dict(orient='records')
    return data_list, column_names, "success_pandasql"

  except Exception as e:
    error_message = f"$$FAILED$$ Error during pandasql execution: {e}. SQL: {sql_instruction}"
    print(error_message)
    return None, None, error_message


## -------------------------------

def tool_annotate_data(state: AgentState):
  action = state['actions'][-1]
  action_details = action['action_details']
  action_num = action['action_num']  # Pass to tool_annotate_dataframe
  model_type = state['model_type']
  api_key = state['api_key']
  updated_state = copy.deepcopy(state)
  current_output_log = updated_state.get('output', [])
  total_tool_input_tokens = 0  # For the whole tool_annotate_data
  total_tool_output_tokens = 0

  if not action_details:
    no_action_entry = OutputEntry(
      step_no=len(current_output_log) + 1,
      planned_action=updated_state['current_step_reason'],
      output={"status": "Skipped - No action details"},
      insight=None
    )
    current_output_log.append(no_action_entry)
    updated_state['output'] = current_output_log
    # Add to token_tracker if needed, though 0 for this path
    return updated_state

  for i, action_detail in enumerate(action_details):
    instruction = action_detail['instruction']
    target_data_sources = action_detail['target_data_sources']  # For logging
    step_task_description = f"Annotating data. Instruction: {instruction[:100]}..."  # For logging

    try:

      action_result, call_input_tokens, call_output_tokens = asyncio.run(
        tool_annotate_dataframe_async(
          model_type,
          api_key,
          action_detail,
          current_output_log
        )
      )

    except Exception as e:  # Catch errors from asyncio.run or the async function
      traceback.print_exc()
      print(f"Error running async annotation: {e}")
      action_result = {
        "status": f"$$FAILED$$ during async execution: {e}",
        "data_extracted_name": None, "column_name": None, "data": None
      }
      call_input_tokens, call_output_tokens = 0, 0
    updated_state['messages'].append(HumanMessage(content=action_result['status']))
    total_tool_input_tokens += call_input_tokens
    total_tool_output_tokens += call_output_tokens

    output_content_for_log = {
      "status": action_result['status'],
      "data_extracted_name": action_result.get('data_extracted_name'),
      "column_name": action_result.get('column_name'),
      # "data" will be added below
    }

    if "$$FAILED$$" in action_result['status']:
      updated_state['retries_remaining'] -= 1
      output_entry = OutputEntry(
        step_no=len(current_output_log) + 1,
        planned_action=updated_state['current_step_reason'],
        executed_action={"action": instruction, "action_type": "TEXT_PROMPT"},
        output=output_content_for_log,
        insight=None
      )
      current_output_log.append(output_entry)

      if updated_state['retries_remaining'] >= 0:
        add_step = {'tool_name': Action_Type.ANNOTATE, 'reason': "Previous annotation failed. Retrying."}
      else:
        add_step = {'tool_name': Action_Type.END, 'reason': "Annotation failed after max retries."}
        updated_state['final_response'] = "Answer generation failed due to annotation error."
      updated_state['remaining_steps'].append(add_step)
      updated_state['output'] = current_output_log
      # Update token tracker before returning
      updated_state['token_tracker']['workflow_execution'][model_type]['input_tokens'] += total_tool_input_tokens
      updated_state['token_tracker']['workflow_execution'][model_type]['output_tokens'] += total_tool_output_tokens
      return updated_state
    else:  # Success or empty
      if updated_state['retries_remaining'] < updated_state['max_retries']:
        updated_state['retries_remaining'] += 1

      output_content_for_log["data"] = action_result.get('data_extracted')

      output_entry = OutputEntry(
        step_no=len(current_output_log) + 1,
        planned_action=updated_state['current_step_reason'],
        executed_action={"action": instruction, "action_type": "TEXT_PROMPT"},
        output=output_content_for_log,
        insight=None
      )
      current_output_log.append(output_entry)
      # No more writing to QnA_intermediate_data_log table

  updated_state['output'] = current_output_log
  updated_state['token_tracker']['workflow_execution'][model_type]['input_tokens'] += total_tool_input_tokens
  updated_state['token_tracker']['workflow_execution'][model_type]['output_tokens'] += total_tool_output_tokens
  print("Exited Annotate Data")
  return updated_state


## -------------------------------

async def annotate_single_row_async(
        row_dict_str: str,
        instruction_for_llm_task: str,
        model_type: str,
        api_key: str
) -> tuple[str, int, int]:
  """
  Annotates a single row asynchronously using the user's original prompt structure.
  Returns the annotation string, input tokens, and output tokens.
  """

  annotation_system_message_content = f"""
    The rows of the data in the temp table will be provided row by row in a dictionary format.
    Each row of the dictionary needs to be annotated based on the following instructions.
    ```
    {instruction_for_llm_task}
    ```

    The task at hand might sometimes by subjective/ambiguous (e.g. judging sentiment).

    Still try labelling/tagging to the best of your ability, preferably tagging those ambiguous cases towards what the user wants to search for.

    Provide only the relevant annotation (label/tag) for that row and nothing else.

    All annotations (labels/tags) must be LOGICAL and STRICTLY follow the instructions.

    DO NOT enclose the annotations in `[]`. DO NOT return any other keyword/phrase except a valid label/tag.
    """

  row_specific_human_prompt_content = f"""
    The following is the data stored in the current row:
    ```
    {row_dict_str}
    ```

    Go through it slowly and carefully and generate the valid label/tag based on the above instructions.
    """

  messages_for_llm_call = [
    SystemMessage(content=annotation_system_message_content),
    HumanMessage(content=row_specific_human_prompt_content)
  ]

  _, actual_llm_response_content, in_tokens, out_tokens = await async_chat_with_model(
    model_type=model_type,
    api_key=api_key,
    messages=messages_for_llm_call,
    temperature=0,
    max_tokens=512,  # Your original max_tokens
    json_schema={}  # Assuming plain text annotation response
  )

  # Your original cleaning logic
  cleaned_response = actual_llm_response_content.strip()
  cleaned_response = cleaned_response.replace("```python", "").replace("```", "").replace("```json", "").replace("```",
                                                                                                                 "")

  return cleaned_response, in_tokens, out_tokens


##-----------------------------

async def tool_annotate_dataframe_async(
        model_type: str,
        api_key: str,
        action_detail: Action_Details,
        agent_output_log: list
) -> tuple[dict, int, int]:
  total_input_tokens_for_tool = 0
  total_output_tokens_for_tool = 0
  action_result = {}

  if len(action_detail['target_data_sources']) > 1:
    action_result['status'] = "$$FAILED$$ to annotate data. `annotate_data` tool expects a single target data source."
    action_result['data_extracted'], action_result['data_extracted_name'], action_result[
      'column_name'] = None, None, None
    return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool

  print(f"Tool annotate dataframe async - action_detail = {action_detail}")
  target_data_source_type = action_detail['target_data_sources'][0]['source_type']
  target_data_source_name = action_detail['target_data_sources'][0]['source_name']
  instruction_for_llm_task_from_action_detail = action_detail['instruction']
  initial_df = None

  # Fetch DataFrame from log
  if target_data_source_type == Data_Source_Type.TEMP_TABLE:
    found_df = False
    for entry in reversed(agent_output_log):
      if entry.get('output') and entry['output'].get('data_extracted_name') == target_data_source_name:
        if 'data' in entry['output'] and entry['output']['data']:
          df_data_list = entry['output']['data']
          try:
            initial_df = pd.DataFrame(df_data_list)
            found_df = True
          except Exception as e:
            action_result[
              'status'] = f"$$FAILED$$ Could not decode/create DataFrame for '{target_data_source_name}': {e}"
            return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool
          break

    if not found_df:
      action_result[
        'status'] = f"$$FAILED$$ Data source '{target_data_source_name}' not found in agent output log for annotation."
      return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool

  elif target_data_source_type == Data_Source_Type.TABLE:
    # source_connection_details = action_detail["target_data_sources"][0].get("db_connection_details",
    #                                                                         db_connection_details)

    target_data_source_db_uri = action_detail['target_data_sources'][0]['source_db_uri']
    target_data_db_type = action_detail['target_data_sources'][0]['db_type']
    engine = create_connection(target_data_source_db_uri)
    initial_df = pd.read_sql_query(f"SELECT * FROM `{target_data_source_name}`", con=engine)
    engine.dispose()  # Close the connection after reading

  annotation_limit = get_annotation_limit()

  if initial_df is not None and len(initial_df) > annotation_limit:
    raise StructuredRecordLimitError(
      f"Encountered data with more than {annotation_limit} rows for annotation. Please contact support if you want to raise your quota")

  if initial_df is None or initial_df.empty:
    action_result['data_extracted'] = json.dumps([])
    action_result['data_extracted_name'] = f"annotate_data_{str(time.time()).replace('.', '_')}"
    action_result['status'] = "Zero records found for annotation. Original data was empty."
    action_result['column_name'] = None
    return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool

  # --- Async Parallel Annotation ---
  row_dict_strings_for_llm = [str(row.to_dict()) for _, row in initial_df.iterrows()]

  annotation_tasks = []
  for row_str in row_dict_strings_for_llm:
    annotation_tasks.append(
      annotate_single_row_async(
        row_str,
        instruction_for_llm_task_from_action_detail,  #
        model_type,
        api_key
      )
    )

  results_from_gather = await asyncio.gather(*annotation_tasks, return_exceptions=True)

  annotations_results_ordered = [None] * len(initial_df)
  for i, result_item in enumerate(results_from_gather):
    if isinstance(result_item, Exception):
      print(f'Row index {i} generated an exception during async annotation: {result_item}')
      annotations_results_ordered[i] = f"ANNOTATION_ERROR: {type(result_item).__name__}"
      if isinstance(result_item, RateLimitError):  # Check for specific RateLimitError
        action_result[
          'status'] = "$$FAILED$$ Rate limit hit during annotation. Consider reducing concurrency or adding delays."
    else:
      annotation_text, in_tokens, out_tokens = result_item
      annotations_results_ordered[i] = annotation_text
      total_input_tokens_for_tool += in_tokens
      total_output_tokens_for_tool += out_tokens

  # If a rate limit error occurred in any task, we might want to fail the whole step early
  if "$$FAILED$$ Rate limit hit" in action_result.get('status', ''):
    return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool

  column_name_prompt = f"""
    Given the annotation instruction:
    ``{instruction_for_llm_task_from_action_detail}``
    Generate a concise, SQL-friendly column name (e.g., using underscores, no spaces) for the annotations.
    The column name should clearly represent the purpose of the annotation.
    Return ONLY the column-name, without any extra verbiage or quotes.
    Ensure the name is unique and not one of these existing column names:
    {str(initial_df.columns.tolist())}
    """
  messages_llm_col = [HumanMessage(content=column_name_prompt)]
  # Assuming chat_with_gpt handles empty json_schema correctly for text response
  _, col_name_response, in_tokens_col, out_tokens_col = await async_chat_with_model(
    model_type=model_type, api_key=api_key, messages=messages_llm_col,
    temperature=0, max_tokens=64, json_schema={}
  )
  column_name = col_name_response.strip().replace(" ", "_").replace("-", "_")  # Basic cleaning
  original_proposed_col_name = column_name
  count = 1
  while column_name in initial_df.columns:  # Ensure uniqueness
    column_name = f"{original_proposed_col_name}_{count}"
    count += 1

  total_input_tokens_for_tool += in_tokens_col
  total_output_tokens_for_tool += out_tokens_col

  initial_df[column_name] = annotations_results_ordered

  # Fill missing values (remains synchronous)
  for col in initial_df.columns:
    if initial_df[col].dtype == 'object':
      initial_df[col] = initial_df[col].fillna('')
    elif np.issubdtype(initial_df[col].dtype, np.number):
      initial_df[col] = initial_df[col].astype(float).where(initial_df[col].notnull(), None)
    elif np.issubdtype(initial_df[col].dtype, np.datetime64):
      initial_df[col] = initial_df[col].where(initial_df[col].notnull(), None)
      initial_df[col] = initial_df[col].apply(lambda x: x.isoformat() if pd.notnull(x) else None)

  data_extracted_list = initial_df.to_dict(orient='records')
  data_id = str(time.time()).replace('.', '_')
  action_result['data_extracted_name'] = f"annotate_data_{data_id}".replace("-", "_")
  action_result['data_extracted'] = data_extracted_list
  action_result['column_name'] = column_name
  action_result['status'] = f"""
    Successfully annotated data (async).
    Annotated data stored in-memory with name {action_result['data_extracted_name']}.
    Annotations in column `{column_name}`.
    """
  return action_result, total_input_tokens_for_tool, total_output_tokens_for_tool


## -------------------------------

def tool_summarise_answer(state: AgentState):
  total_input_tokens = 0
  total_output_tokens = 0

  print("Entered Summary step")

  action = state['actions'][-1]
  action_details = action['action_details']
  # client_id, project_id = state['client'], state['project_id']
  messages_history, user_query_orig = state["messages"], state["user_query"]
  model_type = state['model_type']
  api_key = state['api_key']
  agent_output_log = state.get('output', [])  # Get the log of OutputEntry

  updated_state = copy.deepcopy(state)  # Make a copy to modify

  reference_data_for_prompt_str = ""
  final_table_data_list = []

  data_with_instructions_for_llm = "Given below is the final dataset(s) that need to be reviewed and summarised to create the final answer.\n"

  if not action_details:
    updated_state["insight"] = "No specific data provided for summarization."
    updated_state["confidence"] = "LOW"

    return updated_state

  for i, current_action_detail in enumerate(action_details):  # current_action_detail is for THIS summarization step
    target_data_sources_for_summary = current_action_detail['target_data_sources']
    print(target_data_sources_for_summary)
    instruction_for_summary = current_action_detail['instruction']

    # Accumulate data string for this specific action_detail
    current_action_detail_data_str = ""

    for s in target_data_sources_for_summary:
      if 'source_db_uri' not in s and s['source_type'] == Data_Source_Type.TABLE:
        # search for connection details in state.shortlisted_user_sources
        for user_source in state['shortlisted_user_sources']:
          if user_source['tablename'] == s['source_name']:
            s['source_db_uri'] = user_source.get('source_db_uri')
            s['db_type'] = user_source.get('db_type')
            break

    for j, source_info in enumerate(target_data_sources_for_summary):
      source_name = source_info['source_name']
      source_type = source_info['source_type']
      step_data_list = None  # List of dicts

      try:
        if source_type == Data_Source_Type.TEMP_TABLE:
          found_df = False
          for entry in reversed(agent_output_log):
            if entry['output'] and entry['output'].get('data_extracted_name') == source_name:
              if 'data' in entry['output'] and entry['output']['data']:
                df_list = entry['output']['data']
                step_data_list = df_list
                found_df = True
                break
          if not found_df:
            print(f"Warning: Intermediate source '{source_name}' not found for summarization.")
            # step_data_list remains None

        elif source_type == Data_Source_Type.TABLE:
          source_db_uri = source_info.get('source_db_uri')
          engine = create_connection(source_db_uri)
          table_name_to_query = source_name.replace(".csv", "")
          query = f"SELECT * FROM `{table_name_to_query}`"
          if source_info.get("db_type", "").lower() == SNOWFLAKE:
            query = query.replace("`", "")
          df_orig = pd.read_sql_query(query, con=engine)
          if engine: engine.dispose()  # Close the connection after reading
          # Fill NaNs for consistency before converting to dict
          for col in df_orig.columns:
            if df_orig[col].dtype == 'object':
              df_orig[col] = df_orig[col].fillna('')
            elif np.issubdtype(df_orig[col].dtype, np.number):
              df_orig[col] = df_orig[col].astype(float).where(df_orig[col].notnull(), None)
            elif np.issubdtype(df_orig[col].dtype, np.datetime64):
              df_orig[col] = df_orig[col].where(df_orig[col].notnull(), None)
              df_orig[col] = df_orig[col].apply(lambda x: x.isoformat() if pd.notnull(x) else None)
          step_data_list = df_orig.to_dict(orient='records')

      except Exception as e:
        print(f"Error loading data for summarization for source {source_name}: {e}")
        step_data_list = None  # Ensure it's None on error

      if step_data_list is not None and len(step_data_list) > 0:
        # For LLM prompt (string representation)
        df_for_prompt = pd.DataFrame(step_data_list)  # Create DF for easy string conversion
        current_action_detail_data_str += f"\nReference dataset #{j} (Name: {source_name}) for action detail #{i}:\n```\n{df_for_prompt.to_string(index=False, max_rows=10)}\n```\n"  # Show limited rows
        if len(df_for_prompt) > 10:
          current_action_detail_data_str += f"... (and {len(df_for_prompt) - 10} more rows)\n"

        # For final tableData
        final_table_data_list.append({
          'data_name': source_name,  # Add a name to identify the data in tableData
          'data': step_data_list,
          'headers': list(step_data_list[0].keys()) if step_data_list else []
        })
      elif step_data_list == []:  # Explicitly empty
        current_action_detail_data_str += f"\nReference dataset #{j} (Name: {source_name}) for action detail #{i} is EMPTY.\n"
        final_table_data_list.append({
          'data_name': source_name,
          'data': [],
          'headers': []  # Or try to get headers from a schema if available
        })
      else:  # step_data_list is None (error or not found)
        current_action_detail_data_str += f"\nCould not load reference dataset #{j} (Name: {source_name}) for action detail #{i}.\n"

    if not current_action_detail_data_str.strip():
      data_with_instructions_for_llm += f"\nNo data was successfully loaded for action detail #{i}. Instruction was: '{instruction_for_summary}'. If this data is crucial, state that the answer cannot be provided due to missing data.\n"
    else:
      data_with_instructions_for_llm += f"\nFor action detail #{i}:\n{current_action_detail_data_str}"
      data_with_instructions_for_llm += f"Instruction for reviewing the above data for action detail #{i}:\n```\n{instruction_for_summary}\n```\n"

  # LLM call for summarization
  current_llm_messages = list(messages_history)  # Make a mutable copy for this call
  current_llm_messages.append(HumanMessage(content=data_with_instructions_for_llm))

  response_instruction_prompt = f"""
    Can you go through the reference dataset(s)/text(s) provided above, in line with the provided instructions against each... and try to answer the original user query

    Sharing the original udser query again, for your reference.
    ```
    {user_query_orig}
    ```

    While writing your answer, ignore any mention of 'creating charts/visualisation' in the query.
    That will be done separately once we have the answer and the final data

    Try leveraging the references intelligently, taking into account all direct/indirect cues related to the query that might be provided in it.
    If there are multiple data sources from which data needs to be summarised in more than one steps, carefully execute the steps sequentially. Finally, go throught the original user query and generate the final response.

    Here are some guidelines that can help you do that, before you start answering
    1. Sometimes queries could be related to some minor facts/figures in the references. So scan the references carefully noting down every minute detail, before you try to answer the query
    2. In your answer, don't make any explicit mention to the references provided using phrases like 'Based on the provided context' OR 'Based on the above references' OR 'Based on the datasets' etc...
    3. Finally, if you think that the query absolutely cannot be answered because of the reasons below, start your answer ONLY with the phrase 'NOT ANSWERABLE.' (no other verbiage) and then provide a reason for your answer. Don't miss starting with the phrase 'NOT ANSWERABLE' at any cost
      3.1. the query bears absolutely no relation to the references provided
      3.2. the query is ambiguous and doesn not explicitly correlate with any of the main issues/subject of the references provided
    4. If any annotations are done previously, go through each annotation row-by-row and make proper use of the annotated data to answer the query.
    5. Sometimes, a step may contain multiple reference data sources. In that case, go through the entire reference before concluding an answer.

    Return your answer as a valid markdown only, without any quotes
    In case you were not able to answer the query with any of the given reference dataset(s)/text(s), your answer should ONLY start with 'NOT ANSWERABLE' (no other verbiage) followed by a suitable reason
    """
  current_llm_messages.append(HumanMessage(content=response_instruction_prompt))

  final_llm_messages_state, final_response_content, in_tokens, out_tokens = chat_with_model(
    messages=current_llm_messages, temperature=0, max_tokens=4096, model_type=model_type, api_key=api_key
  )
  total_input_tokens += in_tokens
  total_output_tokens += out_tokens
  final_response_content = final_response_content.replace("```markdown", "").replace("```", "")

  # LLM call for chart type
  chart_type_prompt_messages = [HumanMessage(content=f"""
    Finally, now if the user has asked for a chart or a graph to be plotted in their query, detect the chart type from among 'bar', 'line', 'scatter', 'pie'.
    Return only the name of the chart (from the above chart types) as the response, in lower case.
    If they haven't asked for any chart or graph, simply return 'NA' as the response.
    For reference, here's the original user query:
    ```
    {user_query_orig}
    ```
    """)]  # Use a new message list for this specific, short task
  _, chart_type_response, in_tokens_chart, out_tokens_chart = chat_with_model(
    messages=chart_type_prompt_messages, temperature=0, max_tokens=50, model_type=model_type, api_key=api_key
  )  # max_tokens can be small
  total_input_tokens += in_tokens_chart
  total_output_tokens += out_tokens_chart
  chart_type = chart_type_response.strip().lower()

  updated_state["messages"] = final_llm_messages_state  # Update state with messages from summary call
  updated_state["insight"] = final_response_content
  updated_state["confidence"] = 'HIGH'  # Or determine based on response
  updated_state["chart"] = {'chartType': chart_type if chart_type in ['bar', 'line', 'scatter', 'pie'] else 'NA'}
  updated_state[
    "tableData"] = final_table_data_list  # This now contains a list of dicts, each with data_name, data, headers
  updated_state['token_tracker']['workflow_execution'][model_type]['input_tokens'] += total_input_tokens
  updated_state['token_tracker']['workflow_execution'][model_type]['output_tokens'] += total_output_tokens

  # Log this summarization step
  current_output_log = updated_state.get('output', [])
  last_main_instruction = "N/A"
  if action_details:  # These are the summarization action_details
    last_main_instruction = action_details[-1]['instruction']  # Or concatenate all instructions

  output_entry = OutputEntry(
    step_no=len(current_output_log) + 1,
    planned_action=updated_state['current_step_reason'],
    executed_action={"action": last_main_instruction, "action_type": "TEXT_PROMPT"},
    insight=final_response_content
  )
  current_output_log.append(output_entry)
  updated_state['output'] = current_output_log

  return updated_state


## -------------------------------
def ask_bot_csv_excel_db(client, project_id, filenames, model_type, api_key, query):

  token_tracker = {}

  workflow_builder = StateGraph(AgentState)

  # Define the nodes
  workflow_builder.add_node("agent", agent)
  workflow_builder.add_node("query_data", tool_query_data)  # retrieve reference data from docstore or database
  workflow_builder.add_node("annotate_data", tool_annotate_data)  # review and annotate retrieved data
  workflow_builder.add_node("summarise_answer", tool_summarise_answer)  # generate final response using retrieved reference data

  # Build graph
  workflow_builder.set_entry_point("agent")
  workflow_builder.add_conditional_edges("agent", select_next_action, {"query_data": "query_data", "annotate_data": "annotate_data", "summarise_answer": "summarise_answer", END: END})
  workflow_builder.add_edge("query_data", "agent")
  workflow_builder.add_edge("annotate_data", "agent")
  workflow_builder.add_edge("summarise_answer", "agent")

  # Compile
  workflow = workflow_builder.compile()
  workflow_image = workflow.get_graph().draw_mermaid_png()

  # Get shortlisted (relevant) user sources
  shortlisted_filenames = []
  start = time.time()
  shortlisted_filenames, input_tokens, output_tokens = shortlist_user_sources(user_query = query, user_sources = filenames, model_type = model_type, api_key = api_key)
  print(f"Shortlisting user sources took {time.time() - start} seconds")
  token_tracker.update(
      {
          "shortlist_user_sources": {
              model_type: {"input_tokens":  input_tokens, "output_tokens": output_tokens}
          }
      }
  )

  print("#######################################################################################")
  logger.info(f"Shortlisted files {shortlisted_filenames}")
  print("#######################################################################################")

  # Ask the agent to create an initial plan/route for accomplishing the task
  remaining_steps = []
  if len(shortlisted_filenames) == 0:

    messages = prepare_initial_message_thread(user_query = query, user_sources = shortlisted_filenames, model_type=model_type, api_key=api_key)
    remaining_steps = [{"tool_name": "__end__", "reason": "No relevant sources found"}]
    plan = remaining_steps.copy()
    token_tracker.update(
        {
            "prepare_initial_message_thread": {
                model_type: {"input_tokens":  0, "output_tokens": 0}
            }
        }
    )
  else:
    messages = prepare_initial_message_thread(user_query = query, user_sources = shortlisted_filenames, model_type=model_type, api_key=api_key)
    start2 = time.time()
    messages, response, input_tokens, output_tokens = chat_with_model(messages = messages, temperature = 0, max_tokens = 4096, model_type = model_type, api_key = api_key)

    print(f"messages: {messages}")
    print(f"Outer llm call took {time.time() - start2} seconds")
    response = response.replace("```python","").replace("```json","").replace("```","")

    remaining_steps = eval(response.strip())
    plan = remaining_steps.copy()
    print(f"Plan: {type(remaining_steps)} - {plan}")
    remaining_steps.reverse()
    token_tracker.update(
        {
            "prepare_initial_message_thread": {
                model_type: {"input_tokens":  input_tokens, "output_tokens": output_tokens}
            }
        }
    )



  if len(remaining_steps) == 0:
    remaining_steps = [{"tool_name": "__end__", "reason": "Could not create plan"}]

  print("#######################################################################################")
  logger.info(f"Remaining steps {remaining_steps}")
  print("######################################################################################")
  print(f"Plan of action generated in {time.time() - start} s")

  token_tracker.update(
      {
          "workflow_execution": {
              model_type: {"input_tokens":  0, "output_tokens": 0}
          }
      }
  )

  # Define initial state
  state = {
      "client": client,
      "project_id": project_id,
      "model_type": model_type,
      "api_key": api_key,
      "token_tracker": token_tracker,
      "user_query": query,   # query posed by the user
      "original_user_sources": filenames,   # an initial list of file (sources) selected and given by the user
      "shortlisted_user_sources": shortlisted_filenames,
      "messages": messages,
      "plan": plan,
      "actions": [],
      "retries_remaining": 2,
      "max_retries": 2,
      "current_step_reason": "",
      "remaining_steps": remaining_steps,
      "chart": {'chartType': "NA"},
      "tableData": [{'data': [], 'headers': []}],
      "insight": None,
      "confidence": None,
      "output": []
  }

  updated_state = {}

  # Execution
  for output in workflow.stream(state):
    for key, value in output.items():
      if key == 'agent':
        pprint.pprint(f"Output from node '{key}':")
        pprint.pprint("---")
        pprint.pprint("Proposed Next Action:\n")
        pprint.pprint(value['actions'][-1], indent = 2, width = 80, depth = None)
        pprint.pprint("---")
        pprint.pprint("Updated Plan:\n")
        pprint.pprint(value['remaining_steps'], indent = 2, width = 80, depth = None)
        pprint.pprint("---")
        pprint.pprint(f"Retries Remaining:\n{value['retries_remaining']}")
        pprint.pprint("---")
        pprint.pprint(f"Tokens Consumed:\n")
        pprint.pprint(value['token_tracker'], indent = 2, width = 80, depth = None)
        pprint.pprint("---")
      else:
        pprint.pprint(f"Output from node '{key}':")
        pprint.pprint("---")
        pprint.pprint("Updated Plan:\n")
        pprint.pprint(value['remaining_steps'], indent = 2, width = 80, depth = None)
        pprint.pprint("---")
        pprint.pprint(f"Tokens Consumed:\n")
        pprint.pprint(value['token_tracker'], indent = 2, width = 80, depth = None)
        pprint.pprint("---")
      updated_state = value
    pprint.pprint("----------------")

  if updated_state['insight'] is None:
    updated_state['insight'] = "Apologies but your query does not look relevant to any of the selected files. In case you think otherwise, can you try rephrasing it?"
    updated_state['shortlisted_user_sources'] = [{'displayname': filename['displayname'], 'filetype': filename['filetype'], 'id': filename['id']} for filename in filenames]
    updated_state['confidence'] = "HIGH"
    updated_state['tableData'] = []
    updated_state['chart'] = {'chartType': "NA"}

    no_insight_entry = OutputEntry(
        step_no=len(updated_state.get('output', [])) + 1,
        planned_action=updated_state['current_step_reason'],
        executed_action=None,
        insight="Apologies but your query does not look relevant to any of the selected files. In case you think otherwise, can you try rephrasing it?"
    )
    if 'output' not in updated_state: # Should exist, but good check
        updated_state['output'] = []
    updated_state['output'].append(no_insight_entry)

  filedetails = []
  table_name_update = []
  print('Shortlisted User Sources Loop!')
  for item in updated_state.get('shortlisted_user_sources', []):
    print(item)
    filedetails.append({
      "displayname": item["displayname"],
      "filetype": item["filetype"],
      "id": item["id"]
    })
    table_name_update.append({
      "key": item["tablename"],
      "value": item["displayname"]
    })

  for item in updated_state.get('output', []):
    if "executed_action" in item:
      executed_action = item["executed_action"]
      if "action" in executed_action:
        action = executed_action["action"]
        for subItem in table_name_update:
          action = action.replace(subItem['key'], subItem["value"])
        item["executed_action"]['action'] = action

  final_response = {
    'filedetails': filedetails,
    'confidence': updated_state['confidence'],
    # 'insight': updated_state['insight'],
    # 'tableData': updated_state['tableData'],
    'chart': updated_state['chart'],
    'output': updated_state.get('output', [])
  }

  print(f"Workflow executed in {time.time() - start} seconds")

  return final_response,updated_state['token_tracker']
