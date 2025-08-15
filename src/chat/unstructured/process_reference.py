import ast
import copy
import json
import os
import pickle
import time
import traceback
from itertools import chain

import boto3
import numpy as np
import openai
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from llama_index.core import (
    StorageContext,
    load_index_from_storage
)
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever

from src.app_constants import CONTENT_BASE_PATH, STATIC_FILES_PATH, RESPONSE_JSON_SCHEMA
from src.app_utils import create_embedding, cosine_similarity, confidence_string, chat_with_model, AnsweringConfig

base_path = CONTENT_BASE_PATH
static_path = STATIC_FILES_PATH
response_json_schema = RESPONSE_JSON_SCHEMA


# Ask Questions
def analyse_query(config, query, messages, filename):
  try:
    if os.path.exists(f"{base_path}/{config.client}/{config.project_id}/summary_files/{filename}/summary.md"):
      summary_file_path = f"{base_path}/{config.client}/{config.project_id}/summary_files/{filename}/summary.md"
      with open(summary_file_path, 'r') as markdown_file:
        summary_text = markdown_file.read()
    else:
      summary_file_path = f"{base_path}/{config.client}/{config.project_id}/summary_files/{filename}/summary.txt"
      with open(summary_file_path, 'r') as text_file:
        summary_text = text_file.readlines()

    messages.extend(
        [
            HumanMessage(
                content = f"""
                Here's the summary of the file `{filename}`

                ```
                {summary_text}
                ```
                """
            ),
            HumanMessage(
                content = f"""
                Return your response as a valid JSON with the following keys
                1. 'relevance_flag':
                1.1. If the file appears relevant for answering the user query, this should 'yes, looks relevant' (in lowercase) and nothing else.
                1.2. If the file does not appear relevant for answering the user query, simply return a blank string ''
                2. 'search_query':
                2.1. If the file appears relevant for answering the user query, describe the exact information you want to query from this file. This can either be same as the original user query or a logical subset of the user query, incase there are other files that would be required as well
                2.2. If the file does not appear relevant for answering the user query, simply return a blank string ''

                While writing the search query, you should carefully review the original query and the file details closely to determine what part of the information sought is available, and in what form
                However be very careful so as to not end up introducing a new term/concept/keyword/name/location in the search query, that's not a part of the original query, just because it maybe present in this file's details
                """

            )
        ]
    )

    messages, response, input_tokens, output_tokens = chat_with_model(messages = messages,temperature = 0, max_tokens = 4096, model_type = config.model_type, api_key = config.llm_api_key)
    response = response.replace("```json", "").replace("```", "")
    response = eval(response)

    response['relevance_flag'] = response['relevance_flag'].lower()

    if response['relevance_flag'] == "''":
      response['relevance_flag'] = ""

    if 'yes' in response['relevance_flag']:
      response['relevance_flag'] = "yes"

  except Exception as e:
    raise Exception(f"An error occurred while trying to shortlist from the provided filenames for answering query using LLM: {str(e)}")

  return response, input_tokens, output_tokens


##-----------------------------

def rewrite_query(config, query):
  query_prompt = f"""
  Can you return a rephrased/modified version of the following query?
  Return ONLY the modified/rephrased version in plain text
  ```
  {query}
  ```
  """
  messages = [HumanMessage(content = query_prompt)]
  messages, response, input_tokens, output_tokens = chat_with_model(messages = messages,  temperature = 0.4, max_tokens = 2000, model_type = config.model_type, api_key = config.llm_api_key)

  return response, input_tokens, output_tokens

##-----------------------------

def search_questionnaire(config:AnsweringConfig, query, filename):
  local_list_index_path = f"{base_path}/{config.client}/{config.project_id}/list_index_files/{filename}/"

  possible_references = []

  try:
    questionnaire = pd.read_csv(local_list_index_path + 'questionnaire.csv')
  except FileNotFoundError as e:
    print(f"Couldn't find files from List Index: {str(e)}")

  embedding = create_embedding(text = query, api_key = config.emb_api_key)
  questionnaire['similarities'] = questionnaire.embeddings.apply(lambda x: cosine_similarity(ast.literal_eval(x), embedding))
  questionnaire = questionnaire.sort_values('similarities', ascending=False)
  questionnaire = questionnaire[questionnaire.similarities >= 0.8]
  questionnaire = questionnaire[:3]

  if (questionnaire.shape[0]>0):

    questionnaire = questionnaire.groupby('node_id').aggregate({'questions': lambda x: '; '.join(x), 'similarities': 'max'})
    questionnaire = questionnaire.reset_index(drop = False)
    node_ids = list(questionnaire['node_id'])
    questions = list(questionnaire['questions'])
    similarities = list(questionnaire['similarities'])

    try:
      docstore = open(local_list_index_path + 'docstore.json')
      docstore_data = json.load(docstore)
      for node_id, question, similarity in zip(node_ids, questions, similarities):
        text = docstore_data['docstore/data'][node_id]['__data__']['text']
        possible_references.append({'reference': text, 'question': question, 'confidence': similarity})
    except Exception as e:
      print(f"Couldn't search the List Index for relevant references to answer the query: {str(e)}")

  return possible_references

##-----------------------------

def search_vectorstore(config, query, filename):
  local_vector_index_path = f"{base_path}/{config.client}/{config.project_id}/vector_index_files/{filename}/"

  openai.api_key = config.emb_api_key

  try:
    # rebuild storage context
    storage_context = StorageContext.from_defaults(persist_dir = local_vector_index_path)

    # load index
    index = load_index_from_storage(storage_context = storage_context)

    # configure retriever
    retriever = VectorIndexRetriever(index=index, similarity_top_k=3)

    # get results
    query_engine = RetrieverQueryEngine.from_args(retriever = retriever, response_mode = 'no_text', node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.7)])
    results = query_engine.query(query)

    possible_references = []
    for r in results.source_nodes:
      possible_references.append({'reference': r.node.text, 'confidence': r.score})

  except Exception as e:
    print(f"Couldn't search the Vectorstore for relevant references to answer the query: {str(e)}")

  return possible_references

##-----------------------------

def find_references(config, query, filename):
  with open(f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{filename}/nodes_binary", 'rb') as fp:
        nodes = pickle.load(fp)

  node_text = ""
  for i, node in enumerate(nodes):
      node_text += node.text + "\n"

  if len(nodes) > 1:
      try:
          references_questionnaire = search_questionnaire(config = config,
                                                          query=query,
                                                          filename = filename)
      except Exception as e:
          print(f"Error searching List Index (questionnaire) for file {filename}: {str(e)}")
          references_questionnaire = []

      try:
          references_vectorstore = search_vectorstore(config = config,
                                                      query=query, filename=filename)
      except Exception as e:
          print(f"Error searching Vectorstore for file {filename}: {e}")
          references_vectorstore = []

      references_combined = list(chain(references_questionnaire, references_vectorstore))

      if len(references_combined) > 0:
          # Create a dictionary to store the highest confidence for each reference
          references_final = {}

          for item in references_combined:
              ref = item['reference']
              conf = item['confidence']
              # Update the dictionary only if the confidence is higher or the reference is new
              if ref not in references_final or conf > references_final[ref]['confidence']:
                  references_final[ref] = item

          return list(references_final.values())

      else:
          return []

  else:
      return [{'reference': node_text, 'confidence': 1.0}]

##-----------------------------

def get_response(config: AnsweringConfig, references, queries, messages, filename):
  possible_response = {}

  context_message = HumanMessage(
      content=f"""
    You will now be provided with reference texts from file `{filename}`, that has been found relevant
    Use ONLY these references to draft a potential answer as per this file
    """
  )
  messages.append(context_message)

  for i, reference in enumerate(references):
      reference_message = HumanMessage(
          content=f"""
      Here is reference text #{i}
      ```
      {reference['reference']}
      ```
      """
      )
      messages.append(reference_message)

  final_instructions_message = HumanMessage(
      content=f"""
    For your context, I am also sharing the original user query, along with some alternate adaptations that we used to find the above relevant texts
    This should help you answer efficiently
    ```
    {'...OR...'.join(queries)}
    ```

    Try answering to the best of your ability, sticking to ONLY the last set of reference texts provided for filename `{filename}`
    At the same time, leverage the references intelligently, taking into account all direct/indirect cues related to the query that might be provided in it

    Here are some IMPORTANT guidelines that can help you do that, before you start answering
    1. Sometimes queries could be related to some minor facts/figures in the reference texts. So scan the context carefully noting down every minute detail, before you try to answer the query
    2. Sometimes queries could require traingulation of information across multiple reference texts. Feel free to do so if required for creating your final answer
    3. In your answer, don't make any explicit mention to the reference texts provided using phrases like 'Based on the provided context' OR 'Based on the above references' etc...
    4. Finally, if you think that the query absolutely cannot be answered because of the reasons below, start your answer ONLY with the phrase 'NOT ANSWERABLE.' (no other verbiage) and then provide a reason for your answer. Don't miss starting with the phrase 'NOT ANSWERABLE' at any cost
      4.1. the query bears absolutely no relation to the reference texts provided
      4.2. the query is ambiguous and doesn not explicitly correlate with any of the main issues/subject of the reference text

    Return your answer as a json with the following keys ONLY
    1. 'response': the final answer in plain text ONLY, without any quotes
    2. 'pointers': an array (i.e. enclosed within square brackets []) of only the key/important text blocks from the reference texts that you used to create your response. Make sure that you quote those text blocks verbatim, with the exact case for every letter and the exact spaces-punctuations-newline characters.

    In case you were not able to answer the query with the reference texts provided for filename `{filename}`, your answer should ONLY start with 'NOT ANSWERABLE' (no other verbiage) followed by a suitable reason

    Also do not mention the filename in your response
    """
  )
  messages.append(final_instructions_message)

  try:
      messages, result, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0, max_tokens=4096,
                                                                    model_type=config.model_type, api_key=config.llm_api_key,
                                                                    json_schema=response_json_schema)
      # result = eval(result.replace("```json", "").replace("```", ""))
      # print(result)

      # Parse LLM result to get final answer (Response) and pointers
      response = result['response']
      pointers = result['pointers']

      # Remove punctuation and newline characters from the text blocks in pointers
      # pointers = [re.sub(r'[^\w\s]', '', text).replace('\n', ' ') for text in pointers]

  except Exception as e:
      traceback.print_exc()
      print("sleep for 10sec")
      time.sleep(10)
      try:
          messages, result, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                        max_tokens=4096, model_type=config.model_type,
                                                                        api_key=config.llm_api_key,
                                                                        json_schema=response_json_schema)
          # result = eval(result.replace("```json", "").replace("```", ""))
          # print(result)

          # Parse LLM result to get final answer (Response) and pointers
          response = result['response']
          pointers = result['pointers']
      except Exception as e:
          raise Exception(f"An error occured while trying to generate response using LLM: {str(e)}")

  if ('NOT ANSWERABLE' in response):
      print(response)
      possible_response = {
          'response': response,
          'references': [],
          'pointers': [],
          'questions': [],
          'confidence': 'NA'
      }
  else:
      print(response)
      reference_texts = []
      questions = []
      confidences = []

      for reference in references:
          questions.append(reference['question'] if 'question' in reference.keys() else '')
          reference_texts.append(reference['reference'])

      embedding_queries = [create_embedding(text=query, api_key = config.emb_api_key) for query in queries]
      embedding_queries = np.array(embedding_queries)
      embedding_pointers = [create_embedding(text=pointer, api_key = config.emb_api_key) for pointer in
                            pointers]
      embedding_pointers = np.array(embedding_pointers)

      # Compute cosine similarity for all combinations
      similarity_matrix = np.array([[cosine_similarity(a, b) for b in embedding_pointers] for a in embedding_queries])

      possible_response = {
          'response': response,
          'references': reference_texts,
          'pointers': pointers,
          'questions': questions,
          'confidence': confidence_string(np.max(similarity_matrix))
      }

  return possible_response, input_tokens, output_tokens

##-----------------------------

def get_response_summary(config, possible_responses):
  total_input_token = 0
  token_output_token = 0

  system_message = SystemMessage(
      content = f"""
      Following is a query raised by the user
      ```
      {config.query}
      ```

      And next, you will be shown a set of 'possible' responses found by scanning through one or more data sources
      You are required to go through the responses and create a consolidated summary

      While creating the consolidated summary, you may do one or more of the following, depending upon the intent of the original user query
      1. Simply consolidate information from the different responses
      2. Compare and contrast information from the different responses
      3. Create some aggregated stats from the different responses
      """
  )
  messages = [system_message]

  for i, response in enumerate(possible_responses):
    reference_message = HumanMessage(
        content = f"""
        Here is response #{i} found by scanning through the file `{response['filedetails'][0]['displayname']}`
        ```
        {response['response']}
        ```
        """
    )
    messages.append(reference_message)

  try:
    messages, result, input_tokens, output_tokens = chat_with_model(messages = messages, temperature = 0, max_tokens = 4096, model_type = config.model_type, api_key = config.llm_api_key)
    total_input_token += input_tokens
    token_output_token += output_tokens
  except Exception as e:
    traceback.print_exc()
    print("sleep for 10sec")
    time.sleep(10)
    try:
      messages, result, input_tokens, output_tokens = chat_with_model(messages = messages, temperature = 0, max_tokens = 4096, model_type = config.model_type, api_key = config.llm_api_key)
      total_input_token += input_tokens
      token_output_token += output_tokens
    except Exception as e:
      raise Exception(f"An error occured while trying to generate response using LLM: {str(e)}")

  return result, {'input_tokens': total_input_token, 'output_tokens': token_output_token}

##-----------------------------

def get_context_message(query):
    context_messages = [
            SystemMessage(
                content = """
                You are a helpful assistant for 'Research and Analysis'
                Your role is to help users get answers to queries by gathering, analyzing, and summarizing information across various data sources provided by them.
                Note that some queries may involve triangulating of information from multiple files. In that case, we will need to identify all those files
                """
            ),
            HumanMessage(
                content = f"""
                To start with, given the following query, identify which of the files (details to be shared after this) might be worthi looking into for answering this query
                ```
                {query}
                ```
                """
            )
        ]
    return context_messages


def get_answers_file_level(config, file_data):
    filename = file_data['filename']
    input_token_count = 0
    output_token_count = 0
    # Define S3 credentials
    bucket_name = config.bucket_name
    s3_resource = boto3.resource(
      "s3"
    )
    s3_bucket = s3_resource.Bucket(bucket_name)

    print(file_data)

    sub_path = f"{config.client}/{config.project_id}"

    # Download files from S3
    s3_file_paths = [
        f"{sub_path}/uploaded_files/{filename}/",
        f"{sub_path}/list_index_files/{filename}/",
        f"{sub_path}/vector_index_files/{filename}/",
        f"{sub_path}/summary_files/{filename}/",
        f"{sub_path}/FAQ_files/{filename}/"
    ]

    for s3_file_path in s3_file_paths:
        # Get list of all S3 objects
        uploaded_files_list = []
        for obj in s3_bucket.objects.filter(Prefix=s3_file_path):
            uploaded_files_list.append(obj.key)

        # Download all uploaded files
        os.makedirs(f"{base_path}/{s3_file_path}", exist_ok=True)
        for uploaded_file in uploaded_files_list:
            print(uploaded_file)
            local_path = f"{base_path}/{s3_file_path}" + uploaded_file.replace(s3_file_path, "")
            print(local_path)
            if not os.path.exists(os.path.dirname(local_path)):
                os.makedirs(os.path.dirname(local_path), exist_ok=True)

            s3_resource.Bucket(bucket_name).download_file(uploaded_file, local_path)

    # Assess if file is relevant for answering query
    context_messages = get_context_message(query=config.query)
    response, input_tokens, output_tokens = analyse_query(config = config,
                                                          query=config.query, messages=copy.deepcopy(context_messages), filename=filename
                                                          )
    input_token_count += input_tokens
    output_token_count += output_tokens

    # num_rewrites = 3
    references = []
    print(f"Analayse Query Response - {response}")
    print(response)

    if "yes" in response['relevance_flag'].lower():
        sub_query = response['search_query']
        possible_queries = [sub_query]
        references = find_references(config = config,
                                     query=sub_query, filename=filename
                                     )
        if len(references) == 0:
            rewrite_attempt = 1

            while rewrite_attempt <= 3:
                sub_query, input_tokens, output_tokens = rewrite_query(config = config,
                                                                       query=sub_query)
                input_token_count += input_tokens
                output_token_count += output_tokens
                references = find_references(config = config, query=sub_query, filename=filename)
                if len(references) != 0:
                    possible_queries.append(sub_query)
                    break
                else:
                    rewrite_attempt = rewrite_attempt + 1

        # while len(references) < 1 and num_rewrites > 0:
        #     references = find_references(client = client, project_id = project_id, filename = filename['filename'], query = sub_query, api_key = api_key)
        #     num_rewrites -= 1

        if len(references) > 0:
            possible_response, input_tokens, output_tokens = get_response(config = config, references=references,
                                                                          queries=possible_queries,
                                                                          messages=copy.deepcopy(context_messages[0:1]),
                                                                          filename=filename
                                                                          )
            input_token_count += input_tokens
            output_token_count += output_tokens
            if not ('NOT ANSWERABLE' in possible_response['response']):
                possible_response.update({'filedetails': [file_data]})
                return possible_response, {'input_tokens': input_token_count, 'output_tokens': output_token_count}

    return None, {'input_tokens': input_token_count, 'output_tokens': output_token_count} ## not shortlisted


# ---------------------------------------------------- NEW CODE ADDED --------------------------------------------------

def get_tag_level_responses(config, file_responses_with_tags):
    """
    Creates tag-level responses by grouping file responses by their tags
    and generating summaries for each tag, plus a cross-tag comparison.

    Args:
        config: AnsweringConfig object
        file_responses_with_tags: List of tuples (response, tags) where response is file response and tags is list of tags

    Returns:
        Dictionary containing tag_responses and tag_comparison_summary
    """
    total_input_tokens = 0
    total_output_tokens = 0

    # Group responses by tags
    tag_to_responses = {}
    tag_to_files = {}

    for response, tags in file_responses_with_tags:
        for tag in tags:
            if tag not in tag_to_responses:
                tag_to_responses[tag] = []
                tag_to_files[tag] = []
            tag_to_responses[tag].append(response)
            tag_to_files[tag].extend(response['filedetails'])

    # Generate summary for each tag
    tag_level_responses = {}

    for tag, responses in tag_to_responses.items():
        if len(responses) == 1:
            # Single response for this tag, use as-is but mark it as tag-level
            tag_level_responses[tag] = {
                'response': responses[0]['response'],
                'tag': tag,
                'files_included': tag_to_files[tag],
                'confidence': responses[0]['confidence']
            }
        else:
            # Multiple responses for this tag, need to summarize
            tag_summary, token_usage = get_tag_summary(config, responses, tag)
            total_input_tokens += token_usage['input_tokens']
            total_output_tokens += token_usage['output_tokens']

            tag_level_responses[tag] = {
                'response': tag_summary,
                'tag': tag,
                'files_included': tag_to_files[tag],
                'confidence': 'AGGREGATED'
            }

    # Generate cross-tag comparison if more than one tag
    tag_comparison_summary = ""
    if len(tag_level_responses) > 1:
        comparison_summary, token_usage = get_cross_tag_comparison(config, tag_level_responses)
        total_input_tokens += token_usage['input_tokens']
        total_output_tokens += token_usage['output_tokens']
        tag_comparison_summary = comparison_summary

    return {
        'tag_responses': tag_level_responses,
        'tag_comparison_summary': tag_comparison_summary
    }, {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens}


##---------------------------------------------------------------------------------------------------

def get_tag_summary(config, responses, tag):
    """
    Summarizes multiple file responses within a single tag.

    Args:
        config: AnsweringConfig object
        responses: List of file-level responses for this tag
        tag: The tag name these responses belong to

    Returns:
        Summarized response text and token usage
    """
    total_input_tokens = 0
    total_output_tokens = 0

    system_message = SystemMessage(
        content=f"""
        Following is a query raised by the user:
        ```
        {config.query}
        ```

        You will be shown responses from multiple files that are all tagged as the group '{tag}'.
        Your task is to create a consolidated summary that represents the collective perspective/information from all files under this group.

        While creating the summary, you should:
        1. Consolidate information from the different responses under this group
        2. Identify common themes and patterns across the responses
        3. Highlight any variations or differences within this group
        4. Provide a coherent narrative that represents the '{tag}' perspective on the query
        5. Only provide the summary content, without any prefix text or acknowledgement (e.g. Here's the summary for you..., Certainly! Let me...)
        6. NOT mention the word 'group' or 'segment' or 'tag' in your response. It's internal terminology and need not be exposed to the user
        """
    )
    messages = [system_message]

    for i, response in enumerate(responses):
        file_names = [file['displayname'] for file in response['filedetails']]
        response_message = HumanMessage(
            content=f"""
            Here is response #{i+1} from files {', '.join(file_names)} (tagged as "{tag}"):
            ```
            {response['response']}
            ```
            """
        )
        messages.append(response_message)

    final_instruction = HumanMessage(
        content=f"""
        Now provide a consolidated summary that represents the collective perspective from all the '{tag}' files.
        Focus on creating a coherent narrative that captures the essence of how this tag group addresses the user's query.
        """
    )
    messages.append(final_instruction)

    try:
        messages, result, input_tokens, output_tokens = chat_with_model(
            messages=messages,
            temperature=0,
            max_tokens=4096,
            model_type=config.model_type,
            api_key=config.llm_api_key
        )
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
    except Exception as e:
        traceback.print_exc()
        print("sleep for 10sec")
        time.sleep(10)
        try:
            messages, result, input_tokens, output_tokens = chat_with_model(
                messages=messages,
                temperature=0,
                max_tokens=4096,
                model_type=config.model_type,
                api_key=config.llm_api_key
            )
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
        except Exception as e:
            raise Exception(f"An error occurred while generating tag summary using LLM: {str(e)}")

    return result, {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens}


##----------------------------------------------------------------------------------------------


def get_cross_tag_comparison(config, tag_level_responses):
    """
    Creates a comparison and contrast summary across different tags.

    Args:
        config: AnsweringConfig object
        tag_level_responses: Dictionary of tag-level responses

    Returns:
        Cross-tag comparison summary and token usage
    """
    total_input_tokens = 0
    total_output_tokens = 0

    system_message = SystemMessage(
        content=f"""
        Following is a query raised by the user:
        ```
        {config.query}
        ```

        You will be shown responses to the above query contextualised to some groups / segments.
        Your task is to write a summary comparing and contrasting the answers across these different groups / segments.

        While wrtiting your response, you should:
        1. Compare and contrast the perspectives/information across different groups / segments, identifying similarities and differences, highlihgting key insights
        2. Structure your response to clearly show how different groups / segments address the query differently
        3. Only provide the summary content, without any prefix text or acknowledgement (e.g. Here's the summary for you..., Certainly! Let me...)
        4. NOT mention the word 'group' or 'segment' or 'tag' in your response. It's internal terminology and need not be exposed to the user
        """
    )
    messages = [system_message]

    for tag, tag_response in tag_level_responses.items():
        file_names = [file['displayname'] for file in tag_response['files_included']]
        tag_message = HumanMessage(
            content=f"""
            Response from group "{tag}" (files: {', '.join(file_names)}):
            ```
            {tag_response['response']}
            ```
            """
        )
        messages.append(tag_message)

    final_instruction = HumanMessage(
        content=f"""
        Now provide a comprehensive summary comparing and contrasting the analysis across all the groups or segments
        Structure your response to clearly show how different groups or segments approach or answer the query, key similarities, differences, insights, any other patterns or trends
        """
    )
    messages.append(final_instruction)

    try:
        messages, result, input_tokens, output_tokens = chat_with_model(
            messages=messages,
            temperature=0,
            max_tokens=4096,
            model_type=config.model_type,
            api_key=config.llm_api_key
        )
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
    except Exception as e:
        traceback.print_exc()
        print("sleep for 10sec")
        time.sleep(10)
        try:
            messages, result, input_tokens, output_tokens = chat_with_model(
                messages=messages,
                temperature=0,
                max_tokens=4096,
                model_type=config.model_type,
                api_key=config.llm_api_key
            )
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
        except Exception as e:
            raise Exception(f"An error occurred while generating cross-tag comparison using LLM: {str(e)}")

    return result, {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens}

def ask_bot(client, project_id, filenames, model_type, query, llm_api_key, emb_api_key, bucket_name, aws_access_key, aws_secret_access_key):

  a_config = AnsweringConfig(
      client = client,
      project_id = project_id,
      filenames = filenames,
      query = query,
      model_type = model_type,
      llm_api_key  = llm_api_key,
      emb_api_key = emb_api_key,
      bucket_name = bucket_name
  )

  try:
    token_tracker = {}

    # Store backup of original query in case we need to generate variations
    query_original = query

    # empty list to store GPT generated responses
    possible_responses = []

    # Create a mapping of filename to display_name
    filename_to_display_name = {filename['filename']: {'displayname': filename['displayname'], 'filetype': filename['filetype'], 'id': filename['id']} for filename in filenames}


    context_messages = [
        SystemMessage(
            content = """
            You are a helpful assistant for 'Research and Analysis'
            Your role is to help users get answers to queries by gathering, analyzing, and summarizing information across various data sources provided by them.
            Note that some queries may involve triangulating of information from multiple files. In that case, we will need to identify all those files
            """
        ),
        HumanMessage(
            content = f"""
            To start with, given the following query, identify which of the files (details to be shared after this) might be worthi looking into for answering this query
            ```
            {query}
            ```
            """
        )
    ]

    filenames_shortlisted = []
    query_for_filenames_shortlisted = []
    # Query analysis to see which files are relevant for answering the query
    for filename in filenames:
        # TODO Trigger lambda instead of function
        response, token_usage = get_answers_file_level(config = a_config, filename=filename['filename'])
        token_tracker.update(
            {
                'get_answers_file_level': {
                    'input_tokens': token_usage['input_tokens'],
                    'output_tokens': token_usage['output_tokens']
            }
                }
        )
        possible_responses.append(response)

    possible_responses = [response for response in possible_responses if response is not None]

    print(possible_responses)

    if len(possible_responses) > 1:
        ## TODO Call this function in lambda
        summarised_response, token_usage = get_response_summary(config= a_config, possible_responses = possible_responses)
        token_tracker.update(
            {
                'get_response_summary': {
                    'input_tokens': token_usage['input_tokens'],
                    'output_tokens': token_usage['output_tokens']
                }
            }
        )
    elif len(possible_responses) == 1:
        summarised_response = possible_responses[0]['response']
    else:
        possible_responses = [
            {
                'response': 'Apologies but your query does not look relevant to any of the selected files. In case you think otherwise, can you try rephrasing it?',
                'references': [],
                'pointers': [],
                'questions': [],
                'confidence': 'HIGH',
                'filedetails': [{'displayname': filename['displayname'], 'filetype': filename['filetype']} for filename
                                in filenames]
            }
        ]

        summarised_response = ""

    tag_level_responses = {}
    tag_comparison_summary = ""

    # Check if any files have tags selected
    files_with_tags = [f for f in filenames if f.get('tags_selected') and len(f['tags_selected']) > 0]

    if files_with_tags and possible_responses:
        # Create mapping of responses to tags
        file_responses_with_tags = []

        # Map file responses to their tags
        filename_to_response = {}
        for response in possible_responses:
            if response and 'filedetails' in response:
                for file_detail in response['filedetails']:
                    filename_to_response[file_detail.get('displayname', '')] = response

        # Collect responses with their tags
        for filename_obj in files_with_tags:
            display_name = filename_obj['displayname']
            tags = filename_obj['tags_selected']

            if display_name in filename_to_response:
                response = filename_to_response[display_name]
                file_responses_with_tags.append((response, tags))

        # Generate tag-level responses if we have tagged responses
        if file_responses_with_tags:
            tag_results, tag_token_usage = get_tag_level_responses(a_config, file_responses_with_tags)
            tag_level_responses = tag_results['tag_responses']
            tag_comparison_summary = tag_results['tag_comparison_summary']

            # Update token tracker
            token_tracker.update({
                'get_tag_level_responses': {
                    'input_tokens': tag_token_usage['input_tokens'],
                    'output_tokens': tag_token_usage['output_tokens']
                }
            })

    return {
        'file_level_responses': possible_responses,
        'file_level_summary': summarised_response,
        'tag_level_responses': tag_level_responses,
        'tag_comparison_summary': tag_comparison_summary,
        'token_tracker': token_tracker
    }

  except Exception as e:
      raise Exception(f"An error occurred while generating response: {e}")

def process_file_tags(client, project_id, filenames, possible_responses, token_tracker, model_type, query, llm_api_key, emb_api_key, bucket_name):
    a_config = AnsweringConfig(
        client=client,
        project_id=project_id,
        filenames=filenames,
        query=query,
        model_type=model_type,
        llm_api_key=llm_api_key,
        emb_api_key=emb_api_key,
        bucket_name=bucket_name,
    )

    tag_level_responses = {}
    tag_comparison_summary = ""

    # Check if any files have tags selected
    files_with_tags = [f for f in filenames if f.get('tags_selected') and len(f['tags_selected']) > 0]

    if files_with_tags and possible_responses:
        # Create mapping of responses to tags
        file_responses_with_tags = []

        # Map file responses to their tags
        filename_to_response = {}
        for response in possible_responses:
            if response and 'filedetails' in response:
                for file_detail in response['filedetails']:
                    filename_to_response[file_detail.get('displayname', '')] = response

        # Collect responses with their tags
        for filename_obj in files_with_tags:
            display_name = filename_obj['displayname']
            tags = filename_obj['tags_selected']

            if display_name in filename_to_response:
                response = filename_to_response[display_name]
                file_responses_with_tags.append((response, tags))

        # Generate tag-level responses if we have tagged responses
        if file_responses_with_tags:
            tag_results, tag_token_usage = get_tag_level_responses(a_config, file_responses_with_tags)
            tag_level_responses = tag_results['tag_responses']
            tag_comparison_summary = tag_results['tag_comparison_summary']

            # Update token tracker
            token_tracker['get_tag_level_responses'] = {
                model_type : {
                    'input_tokens': tag_token_usage['input_tokens'],
                    'output_tokens': tag_token_usage['output_tokens']
                }
            }

    return tag_level_responses, tag_comparison_summary, token_tracker