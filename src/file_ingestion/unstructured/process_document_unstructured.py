
from langchain_core.messages import HumanMessage, SystemMessage
from llama_index.core import (
    Document,
    ListIndex,
    VectorStoreIndex
)

from llama_index.core.node_parser import SentenceSplitter
from fpdf import FPDF
from weasyprint import HTML
import asyncio
import aiofiles
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

import pandas as pd
import numpy as np
import subprocess
import pymupdf
import pickle
import copy
import json
import openai
import time
import os
import re

import nest_asyncio

from src.NotifyApp import NotifyApp
from src.boto_util import get_s3_resource, get_lambda_client
from src.app_utils import chat_with_gpt, create_embedding, upload_files_to_s3, encode_image, download_files_from_s3, \
    async_chat_with_gpt, chat_with_model, async_chat_with_model, cooldown_timer, ProcessingConfig
from src.app_constants import CONTENT_BASE_PATH, GPT_EMBEDDING, STATIC_FILES_PATH, GPT_4O, GPT_40MINI, FONT_TMP, QUESTIONNAIRE_SCHEMA_WITHOUT_ANSWERS, QUESTIONNAIRE_SCHEMA_WITH_ANSWERS

################## CONFIGURING ENVIRONMENT ###############

base_path = CONTENT_BASE_PATH
static_path = STATIC_FILES_PATH
fonts_path = FONT_TMP
questionnaire_json_schema_with_answers = QUESTIONNAIRE_SCHEMA_WITH_ANSWERS
questionnaire_json_schema_without_answers = QUESTIONNAIRE_SCHEMA_WITHOUT_ANSWERS
nest_asyncio.apply()

# Content Chunking & Structuring
def convert_to_pdf(content_path: str, output_path: str, s3_file_path:str):
    """
    Converts a txt/docx/pptx/html file into a PDF and saves it to the provided output path
    Converted PDF name remains the same as that of the original file
    """
    try:
        # If already a pdf, we don't need any processing
        if (content_path.endswith("pdf") | content_path.endswith("PDF")):
            return ("PDF conversion not needed; Already a PDF")

        # For processing simple txt files
        if (content_path.endswith("txt") | content_path.endswith("TXT")):
            pdf = FPDF()
            pdf.add_page()
            # Set font and adjust margins
            # pdf.set_font("Arial", size=12)
            pdf.add_font('DejaVu', '', f'{fonts_path}', uni=True)
            pdf.set_font("DejaVu", size=12)
            pdf.set_auto_page_break(auto=True, margin=15)  # Auto page break with a 15mm bottom margin
            pdf.set_left_margin(10)  # Left margin
            pdf.set_right_margin(10)  # Right margin

            with open(content_path, "r", encoding="utf-8") as file:
                for line in file:
                    # Wrapping long lines if necessary
                    # clean_line = line.replace("₹", "Rs.")
                    # clean_line = strip_non_latin(clean_line)
                    pdf.multi_cell(0, 10, txt=line.strip(), border=0)

            # Generate output file name
            output_file_name = content_path.split("/")[-1].replace('.txt', '.pdf').replace('.TXT', '.pdf')
            pdf.output(f"{output_path}/{output_file_name}")
            return (f"Text File successfully converted to PDF")

        # For processing word docs and ppts
        if (content_path.endswith("docx") | content_path.endswith("pptx")):
            # Run the LibreOffice command to convert the file to PDF
            subprocess.run(['libreoffice', '--headless', '--convert-to', 'pdf', '--outdir', output_path, content_path],
                           check=True)
            return (f"Document successfully converted to PDF")

        # For processing webpages (html content)
        if (content_path.endswith("html")):
            with open(content_path, 'r', encoding='utf-8') as file:
                html_content = file.read()
            output_file_name = content_path.split("/")[-1].replace('.html', '.pdf')
            HTML(string=html_content).write_pdf(f"{output_path}/{output_file_name}")
            return ("Webpage successfully converted to PDF")

    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to convert Document to PDF. Error: {e}")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"File not found: {str(e)}")

    except Exception as e:
        return Exception(f"Failed to convert file to PDF: {str(e)}")


##--------------------------------------------------------------------------------------------------------------------

def create_image_metadata(image_path, config):
    """
    Accepts a jpeg/png image and profiles it
    Returns a detailed metadata around the composition and elements in the image
    """
    final_input_tokens = 0
    final_output_tokens = 0

    try:
        # Convert to base64
        image_base64 = encode_image(image_path)

        # Initial prompt to identify if the image contains a chart
        prompt_identify_chart = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": """
                Please carefully analyze the image and determine if it contains any form of chart or graph, such as:
                - Bar chart
                - Line chart
                - Pie chart
                - Scatter plot
                - Histogram
                - Box plot
                - Heatmap
                - Any other type of graphical representation of data
                If the image contains a chart or graph, answer 'yes'. If it does not, answer 'no'. Please ensure your response is based on the visual elements in the image that clearly indicate a chart or graph.
                """
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                }
            ]
        )

        messages = [prompt_identify_chart]
        messages, chart_check, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                           max_tokens=100, model_type=config.model_type,
                                                                           api_key=config.api_key)
        final_input_tokens += input_tokens
        final_output_tokens += output_tokens

        # Check if the image is a chart
        if "yes" in chart_check.lower():

            # Extract chart dimensions and details
            prompt_extract_data = HumanMessage(
                content=f"""
          Please extract the data points from the provided chart and return them as a JSON object only.
          The JSON object should contain:
          - A list for the X-axis values.
          - A dictionary for the Y-axis, where the keys are the names of the mobile vendors, and the values are lists of corresponding percentages.
          Ensure the output is a valid JSON object without any additional text or explanations.
          """
            )
            messages = messages + [prompt_extract_data]
            messages, chart_data_points, input_tokens_data, output_tokens_data = chat_with_model(messages=messages,
                                                                                               temperature=0,
                                                                                               max_tokens=1000,
                                                                                               model_type=config.model_type,
                                                                                               api_key=config.api_key)
            final_input_tokens += input_tokens_data
            final_output_tokens += output_tokens_data

            # Parse the JSON string
            start = chart_data_points.find('{')
            end = chart_data_points.rfind('}') + 1  # add 1 to include the last brace in the substring
            cleaned_json_string = chart_data_points[start:end]
            chart_data_points = json.loads(cleaned_json_string)

            # Second GPT call for generating a summary of the chart
            prompt_chart_summary = HumanMessage(
                content=f"""
          Please provide a 2-3 line description of the chart, that includes the key observations or trends from the underlying data.
          """
            )
            messages = messages + [prompt_chart_summary]
            messages, chart_summary, input_tokens_summary, output_tokens_summary = chat_with_model(messages=messages,
                                                                                                 temperature=0,
                                                                                                 max_tokens=100,
                                                                                                 model_type=config.model_type,
                                                                                                 api_key=config.llm_api_key)
            final_input_tokens += input_tokens_summary
            final_output_tokens += output_tokens_summary

            # Add the summary to the existing dictionary
            image_metadata = {
                "caption": chart_summary,
                "data": chart_data_points
            }

            image_metadata = json.dumps(image_metadata, ensure_ascii=False, indent=4)

        else:
            prompt_text_img = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": f"""
                  In the image, if there is any overlaid text, return that text otherwise answer that there is no text.
                  """
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                    }
                ]
            )
            messages = [prompt_text_img]
            messages, textual_data, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                                max_tokens=4000, model_type=config.model_type_low_cost,
                                                                                api_key=config.llm_api_key)
            final_input_tokens += input_tokens
            final_output_tokens += output_tokens

            prompt_text = HumanMessage(
                content=f"""
          Now return all the other in-content text elements. These are text elements embedded as a part of (or on top of) the objects in the image. If there are no such elements, answer that there is no text.
          """
            )
            messages = messages + [prompt_text]
            messages, incontent_text_data, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                                       max_tokens=4000,
                                                                                       model_type=config.model_type_low_cost,
                                                                                       api_key=config.llm_api_key)
            final_input_tokens += input_tokens
            final_output_tokens += output_tokens

            prompt_text = HumanMessage(
                content=f"""
          Give a foreground description of the above image.
          Make sure to not include any details related to the overlaid text or the background description in your answer.
          """
            )
            messages = messages + [prompt_text]
            messages, foreground_description, input_tokens, output_tokens = chat_with_model(messages=messages,
                                                                                          temperature=0,
                                                                                          max_tokens=4000,
                                                                                          model_type=config.model_type_low_cost,
                                                                                          api_key=config.llm_api_key)
            final_input_tokens += input_tokens
            final_output_tokens += output_tokens

            prompt_text = HumanMessage(
                content=f"""
          Give a background description of the above image.
          Make sure to not include any details related to the foreground description in your answer.
          """
            )
            messages = messages + [prompt_text]
            messages, background_description, input_tokens, output_tokens = chat_with_model(messages=messages,
                                                                                          temperature=0,
                                                                                          max_tokens=4000,
                                                                                          model_type=config.model_type_low_cost,
                                                                                          api_key=config.llm_api_key)
            final_input_tokens += input_tokens
            final_output_tokens += output_tokens

            prompt_text = HumanMessage(
                content=f"""
          Finally, give a factual 2-3 line description of the image, with important details
          """
            )
            messages = messages + [prompt_text]
            messages, caption, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                           max_tokens=4000, model_type=config.model_type_low_cost,
                                                                           api_key=config.llm_api_key)
            final_input_tokens += input_tokens
            final_output_tokens += output_tokens
            image_metadata = {
                "caption": caption,
                "foreground_description": foreground_description,
                "background_description": background_description,
                "overlaid_text": textual_data,
                "incontent_tetext": incontent_text_data
            }

            image_metadata = json.dumps(image_metadata, ensure_ascii=False, indent=4)

    except Exception as e:
        print(f"An error occurred while creating to get image metadata from LLM: {str(e)}")
        return None, final_input_tokens, final_input_tokens

    return image_metadata, final_input_tokens, final_output_tokens


##--------------------------------------------------------------------------------------------------------------------

def extract_text_and_images_from_single_page_pdf(pdf_path, page_number, output_folder, config):
    pdf_document = pymupdf.open(pdf_path)
    extracted_images = set()
    page = pdf_document.load_page(page_number)
    final_input_tokens = 0
    final_output_tokens = 0

    # Initialize the page JSON
    page_data = {
        "page_number": page_number + 1,
        "text": [],
        "image_paths": []
    }

    # Extract text and font sizes
    page_dict = page.get_text("dict")
    for block in page_dict["blocks"]:
        if "lines" in block:  # Only process text blocks
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"]
                    font_size = span["size"]
                    font_name = span["font"]
                    is_bold = "Bold" in font_name
                    # Append text with font size
                    page_data["text"].append({
                        "text": text,
                        "font_size": font_size,
                        "is_bold": is_bold
                    })

    if len(page_data["text"]) == 0:
        page_data["text"].append({
            "text": page.get_text("text"),
            "font_size": 10,
            "is_bold": False
        })

    # Extract images
    if config.process_images:
        images = page.get_images(full=True)
        if len(images) > 0:
            os.makedirs(f"{output_folder}/images", exist_ok=True)
            for img_index, img in enumerate(images):
                xref = img[0]

                # Avoid extracting the same image multiple times
                if xref in extracted_images:
                    continue  # Skip this image if it was already extracted
                else:
                    extracted_images.add(xref)  # Track extracted image references

                base_image = pdf_document.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]

                image_width = base_image.get("width", 0)
                image_height = base_image.get("height", 0)

                # Filter small images (e.g., logos or icons) if necessary
                if image_width < 50 or image_height < 50:
                    continue  # Skip small logos/icons

                image_name = f"page_{page_number + 1}_image_{img_index + 1}.{image_ext}"
                image_path = os.path.join(f"{output_folder}/images", image_name)

                # Save the image as PNG
                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)

                # Get image metadata
                image_metadata, input_tokens, output_tokens = create_image_metadata(image_path=image_path,
                                                                                    config=config)
                final_input_tokens += input_tokens
                final_output_tokens += output_tokens
                # Append image path and metadata to the page's JSON
                page_data["image_paths"].append(image_path)

                page_data["text"].append(
                    {
                        "text": f"!\n[Image]({image_path})\n{image_metadata}\n\n",
                        "font_size": "NA",
                        "is_bold": "NA"
                    }
                )

    pdf_document.close()

    return page_data, extracted_images, final_input_tokens, final_output_tokens

##--------------------------------------------------------------------------------------------------------------------

def extract_text_and_images_from_pdf(pdf_path, output_folder, config):
    for root, dirs, files in os.walk('/tmp/content'):
        print(f"Directory: {root}")
        for file in files:
            full_path = os.path.join(root, file)
            print(f"  File: {full_path}")
    print(pdf_path)
    print(output_folder)
    final_input_tokens = 0
    final_output_tokens = 0

    try:
        # Open the PDF
        # Prepare master JSON for all pages
        master_json = []

        # Ensure the output folder exists
        os.makedirs(output_folder, exist_ok=True)

        # List to keep track of extracted image references (to avoid duplicates)
        extracted_images = set()

        # Get the number of pages in the PDF
        pdf_document = pymupdf.open(pdf_path)
        page_count = len(pdf_document)
        pdf_document.close()

        # # Loop through all the pages
        # for page_number in range(page_count):
        #   # Load the current page
        #   page_data, page_images = extract_text_and_images_from_single_page_pdf(pdf_path, page_number, output_folder, model_type, model_type2, api_key, process_images)

        #   # Append the page's JSON to the master JSON
        #   master_json.append(page_data)

        #   # Add the extracted images to the set of extracted images
        #   extracted_images.update(page_images)

        # Process pages in parallel using multiprocessing
        with ThreadPoolExecutor() as executor:
            # Submit jobs for all pages
            future_to_page = {
                executor.submit(
                    extract_text_and_images_from_single_page_pdf,
                    pdf_path, page_num, output_folder, config
                ): page_num for page_num in range(page_count)
            }

            # Process results as they complete
            page_results = {}
            for future in as_completed(future_to_page):
                page_num = future_to_page[future]
                try:
                    page_data, page_images, input_token, output_token = future.result()
                    final_input_tokens += input_token
                    final_output_tokens += output_token
                    page_results[page_num] = (page_data, page_images)
                except Exception as e:
                    print(f"Error processing page {page_num}: {str(e)}")
                    # Create an empty page data if processing fails
                    page_results[page_num] = (
                        {"page_number": page_num + 1, "text": [], "image_paths": []},
                        set()
                    )

        # Add results to master_json in correct page order
        for page_number in range(page_count):
            if page_number in page_results:
                page_data, page_images = page_results[page_number]
                master_json.append(page_data)
                extracted_images.update(page_images)

        # Create combined_text
        combined_text = ""
        for page in master_json:
            combined_text += f"Page {page['page_number']}-----------\n"
            for text_item in page["text"]:
                combined_text += f"{text_item['text']}\n"
            combined_text += "\n"

        token_data = {
            "create_image_metadata": {
                config.model_type: {"input_tokens": final_input_tokens, "output_tokens": final_output_tokens}
            }
        }

        return combined_text, token_data

    except Exception as e:
        raise Exception(f"An error occurred while parsing text and images from pdf: {str(e)}")


##--------------------------------------------------------------------------------------------------------------------

def create_unstructured_chunks(content_path, s3_file_path, config):
    """
    Creates fixed-size chunks of uploaded documents in a brute force manner, without taking the document flow into account
    Returns chunks as a set of node objects
    """
    documents = []
    converted_pdf_path = ""
    try:
        # First convert document into a pdf
        output_path = os.path.dirname(content_path)
        conversion_status = convert_to_pdf(content_path=content_path, output_path=output_path, s3_file_path=s3_file_path)
        print(conversion_status)

        converted_pdf_path = ""
        # Then read the pdf and convert it to a Llama Document object
        if (content_path.endswith("pdf") | content_path.endswith("PDF")):
            converted_pdf_path = content_path
        if (content_path.endswith("txt") | content_path.endswith("TXT")):
            converted_pdf_path = output_path + "/" + (os.path.basename(content_path)).replace('.txt', '.pdf').replace(
                '.TXT', '.pdf')
        if (content_path.endswith("docx") | content_path.endswith("pptx")):
            converted_pdf_path = output_path + "/" + (os.path.basename(content_path)).replace('.docx', '.pdf').replace(
                '.pptx', '.pdf')
        if (content_path.endswith("html")):
            converted_pdf_path = output_path + "/" + (os.path.basename(content_path)).replace('.html', '.pdf')
        print(converted_pdf_path)

        pdf_text, token_usage_data = extract_text_and_images_from_pdf(pdf_path=converted_pdf_path,
                                                                      output_folder=output_path, config=config)
        documents.append(Document(text=pdf_text))

        # Convert pdf content into a sequence of node objects, each node having upto 4000 tokens
        node_parser = SentenceSplitter(chunk_size=7500, chunk_overlap=256)
        nodes = node_parser.get_nodes_from_documents(documents)

        return converted_pdf_path, nodes, token_usage_data

    except Exception as e:
        raise Exception(e)


##--------------------------------------------------------------------------------------------------------------------

def parse_markdown_to_json(markdown_text):
    print("Parse Markdown")
    # Regular expression to match headings and their levels
    heading_pattern = re.compile(r'^(#{1,3})\s+(.*)')

    # Parse the markdown and store lines with their heading levels
    lines = markdown_text.splitlines()
    parsed_lines = []
    for line in lines:
        match = heading_pattern.match(line)
        if match:
            level = len(match.group(1))
            title = match.group(2)
            parsed_lines.append({'level': level, 'title': f'{match.group(1)} {title}', 'content': ''})
        else:
            if parsed_lines:
                if 'content' in parsed_lines[-1]:
                    parsed_lines[-1]['content'] += line + '\n'

    # NEW: Determine the minimum heading level to start recursion from
    min_level = min(line['level'] for line in parsed_lines)

    # Helper function to build nested JSON
    def build_json_tree(lines, level):
        print("Build Json Tre:Start")
        tree = []
        while lines:
            line = lines[0]
            if line['level'] == level:
                # Pop the current line and add it as a new section
                current_line = lines.pop(0)
                section = {
                    'title': current_line['title'],
                    'content': current_line['content'].strip(),
                    'sections': build_json_tree(lines, level + 1)
                }
                tree.append(section)
            elif line['level'] < level:
                # If the next line's level is less than the current, stop recursion
                break

        print("Build Json Tree: End")
        return tree

    # Build the JSON tree
    return build_json_tree(parsed_lines, min_level)



##--------------------------------------------------------------------------------------------------------------------

def get_chunks_offline_content(config):
    """
    Downloads all the newly uploaded files (pdf/txt/docx/pptx/html) from S3
    Then creates both unstructured fixed-size chunks (i.e. nde objects) and structured chunks (i.e. document structure in html for now)
    """
    start = time.time()
    token_tracker = {}
    chunking_status = {}

    s3_file_path = f"{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    local_file_path = f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{config.filename}/"

    if config.download_from_s3:
        download_files_from_s3(
            bucket_name = config.bucket_name,
            s3_file_path=s3_file_path,
            local_file_path=local_file_path,
            filename=config.filename,
        )
        chunking_status = {'file': config.filename, 'chunking_status': False, 'upload_status': False,
                           'token_tracker': token_tracker}

    if (config.filename in os.listdir(local_file_path)):
        try:
            # Create unstructured fixed size chunks and save it as a binary object
            converted_pdf_path, nodes, token_tracker_create_unstructured_chunks = create_unstructured_chunks(
                content_path=local_file_path + config.filename, s3_file_path=s3_file_path + config.filename, config=config)
            token_tracker.update(token_tracker_create_unstructured_chunks)
            with open(local_file_path + "nodes_binary", "wb") as fw:
                pickle.dump(nodes, fw)

            print(f"Completed chunking into nodes in {time.time() - start:2f}.")
            chunking_status = {'file': config.filename, 'chunking_status': True, 'upload_status': False,
                               'token_tracker': token_tracker}

        except Exception as e:
            print(time.time() - start)
            raise Exception(f"Couldn't complete chunking into nodes: {e}")

        if config.upload_to_s3:
            upload_files_to_s3(
                bucket_name = config.bucket_name,
                s3_file_path=s3_file_path,
                local_file_path=local_file_path
            )
            chunking_status = {'file': config.filename, 'chunking_status': True, 'upload_status': True,
                               'token_tracker': token_tracker}

    return chunking_status


##--------------------------------------------------------------------------------------------------------------------
#List Index Creation
async def create_questionnaire(text, config, with_answers=True):
    """
    Creates a comprehensive list of questionnaire to represent all the information that can be queries from the passage
    """
    num_questions = (len(text)/1500 + 4) // 5 * 5
    num_questions_str = str(num_questions) + ' - ' + str(num_questions+5)
    # print(num_questions_str)

    if with_answers:
        response_template = """
        {{
          "questionnaire": [
              {{
                "question": "<contents of question 1>",
                "answer": "<contents of answer to question 1>",
                "line_number": "Lines <list of line numbers used to answer question 1>",
                "page_number": "Page <#>"
              }},
              {{
                "question": "<contents of question 2>",
                "answer": "<contents of answer to question 2>",
                "line_number": "Lines <list of line numbers used to answer question 2>",
                "page_number": "Page <#>"
              }},
              {{
                ...
              }}
          ]
        }}
        """
        answer_guidelines = """
        For the answers, make sure that
        1. The answers are concise and to the point and should answer the question completely and accurately
        2. The answers should be in the same format as the question, i.e. short answer questions should have short answers and long answer questions should have long answers
        3. Give the line numbers of the lines used to form the answer in the given format

        The entire QnA should contain enough information to cover all the topics and sub-topics in the text snippet.
        """
        questionnaire_json_schema = questionnaire_json_schema_with_answers
    else:
        response_template = """
        {{
          "questionnaire": [
              {{
                "question": "<contents of question 1>",
                "page_number": "Page <#>"
              }},
              {{
                "question": "<contents of question 2>",
                "page_number": "Page <#>"
              }},
              {{
                ...
              }}
          ]
        }}
        """
        answer_guidelines = ""
        questionnaire_json_schema = questionnaire_json_schema_without_answers

    # annotate line numbers in text
    lines = text.splitlines()
    annotated_lines = [f"Line ### {i + 1}: {line}" for i, line in enumerate(lines)]
    annotated_text = '\n'.join(annotated_lines)

    system_message = SystemMessage(
        content = f"""
        Create a comprehensive questionnaire (upto {num_questions_str} questions) questions using the text snippet provided later delimited by ```

        For each of the questions, make sure that
        1. the questions cover all the topics and sub-topics in the text snippet
        2. the questions cover ALL the facts & figures in the text COMPLETELY
        3. the questions are a good mix of short answer questions (e.g. What's the total sales...) and long-answer questions (e.g. Summarise the total sales and point out ...) around the topics and sub-topics in the text snippet
        4. the questions cover the information given in the text and in as many ways as possible
        5. the order of questions reflect the chronology of information given in the text
        6. include 1-2 questions that are not directly related to the information content of the text but reflect the structuring and ordering of different sections of the text

        {answer_guidelines}

        The text also has Page number markers in the format 'Page ## --------'. These page number markers are prefixed to the contents of that particular page
        While creating the questionnaire, make sure that against every question you also indicate the page number from where the answer will be found, in the format 'Page #'

        Return your response strictly in line with the following JSON schema only, no extra words/keywords
        {response_template}
        """
    )
    user_message = HumanMessage(
        content = f"""
        The text along with line numbers is provided below:
        ```<TextSnippet>
        {annotated_text}
        ```
        """
    )

    messages = [system_message, user_message]

    if config.model_type.startswith('claude'):
        cooldown_timer(65)

    try:
        messages, result, input_tokens, output_tokens = await async_chat_with_model(messages=messages, temperature=0, max_tokens=16000, model_type=config.model_type, api_key=config.llm_api_key, json_schema = questionnaire_json_schema)
    except Exception as e:
        raise Exception(f"An error occurred while creating the questionnaire for ListIndex: {str(e)}")

    # print("Done for ", num_questions_str)
    return result, input_tokens, output_tokens


##--------------------------------------------------------------------------------------------------------------------

async def create_node_listIndex(node, config, with_answers=True):
    questions, input_tokens, output_tokens = await create_questionnaire(text=node.text, config=config, with_answers=with_answers)

    try:
      # questions_list = questions.split('\n')
      # split_questions = [question.split('|') for question in questions_list]
      questions_list = questions['questionnaire']
      curated_questions_list = [question for question in questions_list if len(question.keys())==4 and 'question' in question.keys()]
      curated_questions_list = [question for question in curated_questions_list if question['question'] is not None and len(question['question']) > 0]
      
      questions_df = pd.DataFrame(curated_questions_list)

      if with_answers:
          df_columns = ['questions', 'answers', 'line_number', 'page_number']
      else:
          df_columns = ['questions', 'page_number']
      # questions_df = pd.DataFrame(split_questions, columns=df_columns)
      questions_df.columns = df_columns
      
      questions_df['questions'] = questions_df['questions'].str.strip()
      questions_df['page_number'] = questions_df['page_number'].str.strip()
      
      if with_answers:
          questions_df['answers'] = questions_df['answers'].str.strip()
          questions_df['line_number'] = questions_df['line_number'].str.strip()
      
      questions_df['node_id'] = np.repeat(node.id_, len(curated_questions_list))
    
    except Exception as e:
      print(questions)
      raise Exception(f"An error occurred while creating the List Index for node: {str(e)}")

    return questions_df, input_tokens, output_tokens


##--------------------------------------------------------------------------------------------------------------------

async def create_listIndex(nodes, list_index_path, config, with_answers=True):
    if with_answers:
        questionnaire = pd.DataFrame(columns=['questions', 'answers', 'page_number', 'line_number', 'node_id'])
        print("Creating list index with answers")
    else:
        questionnaire = pd.DataFrame(columns=['questions', 'page_number', 'node_id'])
    total_input_tokens = 0
    total_output_tokens = 0

    try:

        semaphore = asyncio.Semaphore(10)  # Limit to 10 concurrent executions

        async def process_node_with_semaphore(node, config, with_answers=True):
            async with semaphore:
                result = await create_node_listIndex(node, config, with_answers=with_answers)
                return result

        # Create tasks with semaphore control
        tasks = [process_node_with_semaphore(node, config, with_answers=with_answers) for node in nodes]

        # Execute all tasks with controlled concurrency
        results = await asyncio.gather(*tasks)

        # List to store dataframes returned
        all_dataframes = []

        # Process results of async function call
        for questions_df, input_tokens, output_tokens in results:
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            all_dataframes.append(questions_df)

        # Combine all dataframes
        questionnaire = pd.concat(all_dataframes).reset_index(drop=True)

        # print(questionnaire.head())

        # Async friendly create embedding function
        async def create_embedding_async(text, config):
            # print("Text is: ", text)
            return await asyncio.to_thread(create_embedding, text, config.emb_api_key)

        questionnaire = questionnaire[questionnaire['questions'].notnull() & (questionnaire['questions'].str.len() > 0)]

        # Create embeddings concurrently for better performance
        embedding_tasks = [create_embedding_async(text=q, config=config) for q in
                           questionnaire.questions if q is not None and len(q) > 0]
        questionnaire['embeddings'] = await asyncio.gather(*embedding_tasks)

        list_index = ListIndex(nodes)
        list_index.storage_context.persist(list_index_path)
        questionnaire.to_csv(list_index_path + 'questionnaire.csv', index=False)

        token_tracker = {
            "create_questionnaire": {
                config.model_type: {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens}
            }
        }

    except Exception as e:
        raise Exception(f"An error occurred while creating the List Index: {str(e)}")

    return token_tracker


##--------------------------------------------------------------------------------------------------------------------

async def get_listIndex(config):
    """
    Get List Index for a file

    If number of nodes is greater than 5, questionnaire also contains answers along with questions
    Otherwise a list of questionnaire generated for each node
    Min 5-10 questions, Max 20-25 questions

    Args:
        client (str): Client name
        project_id (str): Project ID
        filename (str): Filename
        model_type (str): Model type
        model_type2 (str): Model type Low Cost
        api_key (str): API key
        upload_to_s3 (bool): Flag to upload to S3

    Returns:
        dict: Index status
    """

    print("Creating List Index")
    start = time.time()
    token_tracker = {}
    index_status = {'file': config.filename, 'list_index_creation_status': False, 'upload_status': False,
                    'token_tracker': token_tracker}

    s3_file_path = f"{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    s3_list_index_path = f"{config.client}/{config.project_id}/list_index_files/{config.filename}/"

    local_file_path = f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    local_list_index_path = f"{base_path}/{config.client}/{config.project_id}/list_index_files/{config.filename}/"

    try:
        async with aiofiles.open(local_file_path + 'nodes_binary', 'rb') as fp:
            nodes = await fp.read()
            nodes = pickle.loads(nodes)

        os.makedirs(local_list_index_path, exist_ok=True)

        # if len(nodes) <= 5:
        #   with_answers = False
        # else:
        #   with_answers = True

        token_tracker_create_listIndex = await create_listIndex(nodes=nodes, list_index_path=local_list_index_path,
                                                                config=config,
                                                                with_answers=True)  ## answers created always
        token_tracker.update(token_tracker_create_listIndex)

        index_status = {'file': config.filename, 'list_index_creation_status': True, 'upload_status': False,
                        'token_tracker': token_tracker}

        print(f"Created List Index in: {time.time() - start:.2f}")

    except Exception as e:
        print(time.time() - start)
        raise Exception(f"Couldn't create List Index: {str(e)}")

    if config.upload_to_s3:
        upload_files_to_s3(
            bucket_name=config.bucket_name,
            s3_file_path=s3_list_index_path,
            local_file_path=local_list_index_path
        )
        index_status = {'file': config.filename, 'list_index_creation_status': True, 'upload_status': True,
                        'token_tracker': token_tracker}

    return index_status


##--------------------------------------------------------------------------------------------------------------------
#Vector Index Creation
def create_vectorIndex(nodes, vector_index_path):
    vector_index = VectorStoreIndex(nodes)
    vector_index.storage_context.persist(vector_index_path)


##--------------------------------------------------------------------------------------------------------------------

def get_vectorIndex(config: ProcessingConfig):
    print("Creating Vector Index")
    start = time.time()

    s3_file_path = f"{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    s3_vector_index_path = f"{config.client}/{config.project_id}/vector_index_files/{config.filename}/"

    local_file_path = f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    local_vector_index_path = f"{base_path}/{config.client}/{config.project_id}/vector_index_files/{config.filename}/"

    index_status = {'file': config.filename, 'vector_index_creation_status': False, 'upload_status': False}

    try:
        with open(local_file_path + 'nodes_binary', 'rb') as fp:
            nodes = pickle.load(fp)

        openai.api_key = config.llm_api_key
        os.makedirs(local_vector_index_path, exist_ok=True)
        create_vectorIndex(nodes=nodes, vector_index_path=local_vector_index_path)

        index_status = {'file': config.filename, 'vector_index_creation_status': True, 'upload_status': False}

        print(f"Created Vector Index in: {time.time() - start:.2f}")

    except Exception as e:
        print(time.time() - start)
        raise Exception(f"Couldn't create Vector Index: {str(e)}")

    if config.upload_to_s3:
        upload_files_to_s3(
            bucket_name=config.bucket_name,
            s3_file_path=s3_vector_index_path,
            local_file_path=local_vector_index_path
        )
        index_status = {'file': config.filename, 'vector_index_creation_status': True, 'upload_status': True}

    return index_status


##--------------------------------------------------------------------------------------------------------------------
#Summary & FAQ Creation
def create_summary_from_text(structure, nodes, config, batch_size=2):
    input_tokens = 0
    output_tokens = 0
    # create system message
    if structure == "":
        if len(nodes) == 1 and len(nodes[0].text) < 16000:
            system_message = SystemMessage(
                content=f"""
            Your job is to rewrite the entire document, organising it into meaningful sections/sub-sections

            The rewritten version may be referred to as summary, but you should ensure that the content is not just an abstract or a summary, but just reproduce it with structure in markdown format

            You will be provided with the raw content of the original document, in batches.
            The raw content batch will also have demarcations to indicate the start and end of different pages, so you can map it back to section start and end page numbers

            Return your response as a valid (and properly formatted) markdown, with only the sections/sub-sections and the summarised content within them

            IMPORTANT GUIDELINES
            1. The rewritten version should be created only using the raw content of the original document. Do not add any extra content
            2. The rewrittenversion should only contain a simple structured version of the original document, without paraphrasing or third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
            3. DON'T include page numbers from in the rewritten condensed version
            4. DON't include path to embedded images in the rewritten condensed version
            """
            )
        else:
            system_message = SystemMessage(
                content=f"""
            Your job is to rewrite a condensed version of a document, organised into meaningful sections/sub-sections

            You will be provided with the raw content of the original document, in batches.
            The raw content batch will also have demarcations to indicate the start and end of different pages, so you can map it back to section start and end page numbers
            Use each fresh raw content batch to continuously update the version previously created

            Return your response as a valid (and properly formatted) markdown, with only the sections/sub-sections and the summarised content within them

            IMPORTANT GUIDELINES
            1. The rewritten condensed version should be created only using the raw content of the original document. Do not add any extra content
            2. The rewritten condensed version should reflect the original document (in structure and content) as close as possible
            3. Make sure that the rewritten condensed version of a section/sub-section is smaller than the actual content. At the same time, it shouldn't just be an abstract; it should have all the relevant details
            4. The rewritten condensed version should only contain a simple condensed version of the original document, without paraphrasing or third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
            5. DON'T include page numbers from in the rewritten condensed version
            6. DON't include path to embedded images in the rewritten condensed version
            """
            )

    else:
        system_message = SystemMessage(
            content=f"""
            Your job is to rewrite a condensed version of a document in line with the sections/sub-sections in the following structure
            ```
            {structure}
            ```

            The structure above denotes the different sections and sub-sections (with markdown tags) into which the document is (or could be) structured
            For each section/sub-section, the starting and ending page number (wrt the original document) is also provided
            Here's how you should read every line: [<markdown tag> <section/sub-section text>, <start page>, <end page>]

            You will be provided with the raw content of the original document, in batches.
            The raw content batch will also have demarcations to indicate the start and end of different pages, so you can map it back to section start and end page numbers
            Use each fresh raw content batch to continuously update the summary for each section/sub-section that's relevant to the batch

            Return your response as a valid (and properly formatted) markdown, with only the sections/sub-sections from the above structure and the summarised content within them
            While using the different sections/sub-sections from the structure, include only their names and not square brackets (i.e. []) or page numbers

            The h1 markdown tag ('#') must belong to the overall heading (the title of the document) and should not be used for any other section/sub-section. Lower level headings can be used as necessary.
            Exactly one h1 markdown tag MUST be used in the entire document

            IMPORTANT GUIDELINES
            1. The summary should be created only using the raw content of the original document. Do not add any extra content
            2. The summary should reflect the original document (in structure and content) as close as possible
            3. Not all sections/sub-sections will have content under them. In some cases, the actual content is under the lower most sub-section
            4. So if the original document doesn't detail out a particular section/sub-section header (which is perfectly possible), don't write anything under that section/sub-section
            5. Make sure that the summary of a section/sub-section is smaller than the actual content. At the same time, it shouldn't just be an abstract; it should have all the relevant details
            6. The summary should only contain a summarised version of the original document, without third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
            7. DON'T include page numbers or square brackets around sections/sub-sections from the structure, while writing the summary
            8. DON'T include path to embedded images in the summary
            """
        )
    messages = [system_message]

    if batch_size == 1:
        # Combine text from all nodes in the batch
        batch_text = "\n\n----\n\n".join([node.text for node in nodes])

        user_message = HumanMessage(
            content=f"""
            Here's the raw content of the original document
            ```
            {batch_text}
            ```

            Start generating the summary/restructured version.
            """
        )
        messages.append(user_message)
        messages, summary, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                       model_type=config.model_type, api_key=config.llm_api_key,
                                                                       max_tokens=7500)

    else:
        for i in range(0, len(nodes), batch_size):
            # Get a batch of multiple nodes
            batch_nodes = nodes[i:i + batch_size]
            batch_num = i // batch_size + 1
            num_batches = len(nodes) // batch_size + 1

            # Combine text from all nodes in the batch
            batch_text = "\n\n----\n\n".join([node.text for node in batch_nodes])

            user_message = HumanMessage(
                content=f"""
                Here's batch #{batch_num} of the raw content of the original document
                ```
                {batch_text}
                ```

                Start generating the summary. Or update if a version is already created
                """
            )
            messages.append(user_message)
            messages, summary, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                           model_type=config.model_type, api_key=config.llm_api_key,
                                                                           max_tokens=7500)
            if batch_num < num_batches:
                summary_message = HumanMessage(
                    content=f"This is the updated summary upto batch #{i + 1} \n ```\n{summary}\n```")
            else:
                summary_message = HumanMessage(
                    content=f"This is the final updated summary \n--------\n```{summary}\n```")

            messages = [system_message] + [summary_message]

    summary = summary.replace("```python", "").replace("```markdown", "").replace("```", "")
    # print(summary)

    summary_json = json.dumps(parse_markdown_to_json(summary), indent=2)

    # print(summary_json)

    return summary, summary_json, input_tokens, output_tokens


##--------------------------------------------------------------------------------------------------------------------

async def create_batch_summary_from_metadata(messages, batch_data, config):
    print("Summarising batch", batch_data['batch_num'])
    batch_num = batch_data['batch_num']
    qa_string = batch_data['batch_metadata']  # the metadata is in the form of QnA

    # Form the message chain
    user_message = HumanMessage(
        content=f"""
    Here's batch #{batch_num} of the content of the original document present in the form of QnA
    ```
    {qa_string}
    ```

    Start generating the summary. Or update if a version is already created
    """
    )

    batch_summary_messages = copy.deepcopy(messages)
    batch_summary_messages.append(user_message)
    batch_summary_messages, summary, input_tokens, output_tokens = await async_chat_with_model(
        messages=batch_summary_messages, temperature=0, model_type=config.model_type, api_key=config.llm_api_key, max_tokens=7500)

    summary = {"batch_num": batch_num, "summary": summary}

    return summary, input_tokens, output_tokens


##--------------------------------------------------------------------------------------------------------------------

async def create_summary_from_metadata(structure, config, batch_size=6):
    # create system message
    net_input_tokens = 0
    net_output_tokens = 0

    if structure == "":
        system_message = SystemMessage(
            content=f"""
        Your job is to rewrite a condensed version of a document, organised into meaningful sections/sub-sections if possible

        You will be provided with the content of the original document, in batches (if required) in the form of QnA.
        You will also be provided with the corresponding page numbers and the overall structure of the document for proper sequencing.
        The questions are ordered in sequence of the content in the document. You can use this information to structure the summary properly.

        Return your response as a valid (and properly formatted) markdown, with only the sections/sub-sections and the summarised content within them

        IMPORTANT GUIDELINES
        1. The rewritten condensed version should be created only using the QnA pairs provided. Do not add any extra content
        2. The rewritten condensed version should reflect the original document (in structure and content) as close as possible
        3. The rewritten condensed version should only contain a simple condensed version of the original document, without paraphrasing or third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
        4. Consider the QnA to be an accurate representation of the content in the document. Use the QnA to structure the summary properly.
        5. DON'T include page numbers from in the rewritten condensed version
        6. DON't include path to embedded images in the rewritten condensed version
        """
        )
    else:
        print("Structure present. Using it to create summary")
        system_message = SystemMessage(
            content=f"""
            Your job is to rewrite a condensed version of a document in line with the sections/sub-sections in the following structure
            ```
            {structure}
            ```

            The structure above denotes the different sections and sub-sections (with markdown tags) into which the document is (or could be) structured
            For each section/sub-section, the starting and ending page number (wrt the original document) is also provided
            Here's how you should read every line: [<markdown tag> <section/sub-section text>, <start page>, <end page>]

            You will be provided with the content of the original document, in QnA format.
            Each question has an answer and a corresponding page number from where it was found will also have demarcations to indicate the start and end of different pages, so you can map it back to section start and end page numbers
            Use each fresh raw content batch to continuously update the summary for each section/sub-section that's relevant to the batch

            Return your response as a valid (and properly formatted) markdown, with only the sections/sub-sections from the above structure and the summarised content within them
            While using the different sections/sub-sections from the structure, include only their names and not square brackets (i.e. []) or page numbers

            The h1 markdown tag ('#') must belong to the overall heading (the title of the document) and should not be used for any other section/sub-section. Lower level headings can be used as necessary.
            Exactly one h1 markdown tag MUST be used in the entire document

            IMPORTANT GUIDELINES
            1. The summary should be created only using the provided QnA content derived from the original document. Do not add any extra content
            2. The summary should reflect the original document (in structure and content) as close as possible
            3. Not all sections/sub-sections will have content under them. In some cases, the actual content is under the lower most sub-section
            4. So if the original document doesn't detail out a particular section/sub-section header (which is perfectly possible), don't write anything under that section/sub-section
            5. Make sure that the summary of a section/sub-section is ofsmaller than the actual content. At the same time, it shouldn't just be an abstract; it should have all the relevant details
            6. The summary should only contain a summarised version of the original document, without third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
            7. DON'T include page numbers or square brackets around sections/sub-sections from the structure, while writing the summary
            8. DON'T include path to embedded images in the summary
            """
        )
    messages = [system_message]

    qna_df = pd.read_csv(f"{base_path}/{config.client}/{config.project_id}/list_index_files/{config.filename}/questionnaire.csv")

    # Get all unique node IDs
    unique_node_ids = qna_df['node_id'].unique()

    # Process results
    complete_metadata_by_batch = []
    question_counter = 0
    num_batches = len(unique_node_ids) // batch_size + 1

    # Process in batches of unique node IDs
    if num_batches < 3:
        for i in range(0, len(unique_node_ids), batch_size):
            # Get the current batch of node IDs
            batch_node_ids = unique_node_ids[i:i + batch_size]
            batch_num = i // batch_size + 1
            # print(f"Processing batch {batch_num}/{num_batches} - Node IDs: {batch_node_ids}")

            # Filter dataframe to include only the current batch of node IDs
            batch_df = qna_df[qna_df['node_id'].isin(batch_node_ids)]

            # Convert to the required format
            qa_pairs = batch_df[['questions', 'answers', 'page_number']].to_dict(orient='records')

            # Create the QA string
            qa_string = '\n------\n'.join(
                [f"Q{question_counter + j + 1}: {qa['questions'][3:].lstrip('0123456789. ')} \nA: {qa['answers']}" for
                 j, qa in enumerate(qa_pairs)])
            # print(len(qa_string))

            # Update the question counter for the next batch
            question_counter += len(qa_pairs)

            # Store batch metadata as needed
            batch_metadata = {
                "batch_num": batch_num,
                "batch_metadata": qa_string
            }
            complete_metadata_by_batch.append(batch_metadata)

            # Form the message chain
            user_message = HumanMessage(
                content=f"""
            Here's batch #{batch_num} of the content of the original document present in the form of QnA
            ```
            {qa_string}
            ```

            Start generating the summary. Or update if a version is already created
            """
            )

            messages.append(user_message)

            messages, summary, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                           model_type=config.model_type, api_key=config.llm_api_key,
                                                                           max_tokens=7500)
            if batch_num < num_batches:
                summary_message = HumanMessage(
                    content=f"This is the updated summary upto batch #{i + 1} \n ```\n{summary}\n```")
            else:
                summary_message = HumanMessage(
                    content=f"This is the final updated summary \n--------\n```{summary}\n```")

            messages = [system_message] + [summary_message]
            net_input_tokens += input_tokens
            net_output_tokens += output_tokens

        summary = summary.replace("```python", "").replace("```markdown", "").replace("```", "")

    else:
        for i in range(0, len(unique_node_ids), batch_size):
            # Get the current batch of node IDs
            batch_node_ids = unique_node_ids[i:i + batch_size]
            batch_num = i // batch_size + 1
            # print(f"Processing batch {batch_num}/{num_batches} - Node IDs: {batch_node_ids}")

            # Filter dataframe to include only the current batch of node IDs
            batch_df = qna_df[qna_df['node_id'].isin(batch_node_ids)]

            # Convert to the required format
            qa_pairs = batch_df[['questions', 'answers', 'page_number']].to_dict(orient='records')

            # Create the QA string
            qa_string = '\n------\n'.join(
                [f"Q{question_counter + j + 1}: {qa['questions'][3:].lstrip('0123456789. ')} \nA: {qa['answers']}" for
                 j, qa in enumerate(qa_pairs)])
            # print(len(qa_string))

            # Update the question counter for the next batch
            question_counter += len(qa_pairs)

            # Store batch metadata as needed
            batch_metadata = {
                "batch_num": batch_num,
                "batch_metadata": qa_string
            }
            complete_metadata_by_batch.append(batch_metadata)

        batch_summary_tasks = [create_batch_summary_from_metadata(messages, batch_data, config)
                               for batch_data in complete_metadata_by_batch]
        results = await asyncio.gather(*batch_summary_tasks)

        batch_summaries = []

        for summary, input_tokens, output_tokens in results:
            batch_summaries.append(summary)
            net_input_tokens += input_tokens
            net_output_tokens += output_tokens

        # Sort the summaries by batch number
        batch_summaries.sort(key=lambda x: x['batch_num'])

        # Combine the summaries from all batches
        user_message = """You are presented with the summaries of the data formed in batches. You need to combine these summaries to form a final summary.
        Keep in mind the following guidelines:
        1. Present the data in a properly structured markdown format. You can get an idea of the structure from the batch summaries.
        2. Preserve the order of data while combining the summaries.
        3. Do not mention anything about batches or batch numbers in the final summary. It should just contain the summarised version of the entire data.
        4. Do not add any extra content to the summary. Just combine the summaries.
        5. The final summary should be a condensed version of the original document, without third person phrases like 'This section contains...', 'In this part...', 'This document contains...'
        """

        for batch_summary in batch_summaries:
            batch_num = batch_summary['batch_num']
            summary = batch_summary['summary']
            user_message += f"\n\nBatch {batch_num}\nSummary:\n{summary}\n------------------"

        messages.append(HumanMessage(content=user_message))
        messages, summary, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                       model_type=config.model_type, api_key=config.llm_api_key,
                                                                       max_tokens=7500)
        summary = summary.replace("```python", "").replace("```markdown", "").replace("```", "")
        net_input_tokens += input_tokens
        net_output_tokens += output_tokens

    summary_json = json.dumps(parse_markdown_to_json(summary), indent=2)
    # print(summary_json)
    # summary_json = "{}"

    return summary, summary_json, net_input_tokens, net_output_tokens


##--------------------------------------------------------------------------------------------------------------------

def get_summary(config):
    token_tracker = {}
    print("Creating Summary")
    start = time.time()

    summary_status = {'file': config.filename, 'summary_creation_status': False, 'upload_status': False,
                      'token_tracker': token_tracker}

    s3_file_path = f"{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    s3_summary_path = f"{config.client}/{config.project_id}/summary_files/{config.filename}/"

    local_file_path = f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{config.filename}/"
    local_summary_path = f"{base_path}/{config.client}/{config.project_id}/summary_files/{config.filename}/"

    try:
        os.makedirs(local_summary_path, exist_ok=True)

        document_structure_markdown = ""
        if os.path.exists(local_file_path + 'structure,md'):
            with open(local_file_path + 'structure.md', 'r') as markdown_file:
                document_structure_markdown = markdown_file.read()

        with open(local_file_path + 'nodes_binary', 'rb') as fp:
            nodes = pickle.load(fp)

        if len(nodes) > 5:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            summary, summary_json, input_tokens, output_tokens = loop.run_until_complete(
                create_summary_from_metadata(structure=document_structure_markdown, config=config, batch_size=6))
        else:
            summary, summary_json, input_tokens, output_tokens = create_summary_from_text(
                structure=document_structure_markdown, nodes=nodes, config=config,
                batch_size=2)

        token_tracker.update(
            {
                "get_content_for_sections": {
                    config.model_type: {"input_tokens": input_tokens, "output_tokens": output_tokens}
                }
            }
        )

        try:
            summary_json = json.loads(summary_json)
        except json.JSONDecodeError as e:
            if "extra data" in str(e).lower():
                summary_json = json.loads("[" + summary_json + "]")
            else:
                raise json.JSONDecodeError(str(e))

        # document_summary_json = update_json_with_summaries(json_structure = document_structure_json['document_structure'], summaries = summaries)
        with open(local_summary_path + 'summary.json', 'w', encoding='utf-8') as json_file:
            json.dump(summary_json, json_file, indent=4, ensure_ascii=False)

        with open(local_summary_path + 'summary.md', 'w') as markdown_file:
            markdown_file.write(summary)

        summary_status = {'file': config.filename, 'summary_creation_status': True, 'upload_status': False,
                          'token_tracker': token_tracker}

        print(f"Created Summary in: {time.time() - start:.2f}")

    except Exception as e:
        print(time.time() - start)
        raise Exception(f"Couldn't create Summary: {str(e)}")

    if config.upload_to_s3:
        upload_files_to_s3(
            bucket_name=config.bucket_name,
            s3_file_path=s3_summary_path,
            local_file_path=local_summary_path
        )
        summary_status = {'file': config.filename, 'summary_creation_status': True, 'upload_status': True,
                          'token_tracker': token_tracker}

    return summary_status


##--------------------------------------------------------------------------------------------------------------------

def create_FAQ(summary_path, FAQ_path, config):
    if os.path.exists(summary_path + 'summary.md'):
        with open(summary_path + 'summary.md', 'r') as markdown_file:
            text = markdown_file.read()
    else:
        with open(summary_path + 'summary.txt', 'r') as text_file:
            text = text_file.readlines()

    user_message = HumanMessage(
        content=f"""
      Create a FAQ of 10-15 question-answers using the text below delimited by ```
      Make sure that
      a. the questions cover all the IMPORTANT facts & figures in the text
      b. the questions are a good mix of objective-answer and long-answer questions
      c. the questions cover ONLY the information given in the text and in as many ways as possible
      Also please return each question-answer pair as a json object with the following keys 'question' and 'answer'.
      Multiple question-answer pairs should be returned as an array of json objects.

      ```
      {text}
      ```

      If you are not able to create FAQs, simply return a empty array within quotes '[]'
      """
    )

    messages = [user_message]

    try:
        messages, output, input_tokens, output_tokens = chat_with_model(messages=messages, temperature=0,
                                                                      model_type=config.model_type, api_key=config.llm_api_key)
        output = output.replace('```json', " ").replace('```', " ")
        with open(FAQ_path + 'FAQ.txt', 'w') as f:
            f.write(output)

    except Exception as e:
        raise Exception(f"An error occured while trying to create FAQs using LLM: {str(e)}")

    return input_tokens, output_tokens


##--------------------------------------------------------------------------------------------------------------------

def get_FAQ(config):
    print("Creating FAQ")
    token_tracker = {}
    start = time.time()

    faq_status = {'file': config.filename, 'faq_creation_status': False, 'upload_status': False,
                  'token_tracker': token_tracker}

    s3_summary_path = f"{config.client}/{config.project_id}/summary_files/{config.filename}/"
    s3_FAQ_path = f"{config.client}/{config.project_id}/FAQ_files/{config.filename}/"

    local_summary_path = f"{base_path}/{config.client}/{config.project_id}/summary_files/{config.filename}/"
    local_FAQ_path = f"{base_path}/{config.client}/{config.project_id}/FAQ_files/{config.filename}/"

    try:
        os.makedirs(local_FAQ_path, exist_ok=True)

        input_tokens, output_tokens = create_FAQ(summary_path=local_summary_path, FAQ_path=local_FAQ_path,
                                                 config=config)
        token_tracker.update(
            {
                "create_FAQ": {
                    config.model_type: {"input_tokens": input_tokens, "output_tokens": output_tokens}
                }
            }
        )

        faq_status = {'file': config.filename, 'faq_creation_status': True, 'upload_status': False,
                      'token_tracker': token_tracker}

        print(f"Created FAQ in: {time.time() - start:.2f}")

    except Exception as e:
        print(time.time() - start)
        raise Exception(f"Couldn't create FAQ: {str(e)}")

    if config.upload_to_s3:
        upload_files_to_s3(
            bucket_name= config.bucket_name,
            s3_file_path=s3_FAQ_path,
            local_file_path=local_FAQ_path
        )
        faq_status = {'file': config.filename, 'faq_creation_status': True, 'upload_status': True,
                      'token_tracker': token_tracker}

    return faq_status


##--------------------------------------------------------------------------------------------------------------------
#Process Document
def create_list_and_vector_index(config):
    # Create List Index in an event loop
    loop = asyncio.get_event_loop()
    list_index = loop.run_until_complete(
        get_listIndex(
            config=config
        )
    )

    # Create Vector Index
    vector_index = get_vectorIndex(
        config=config
    )

    return list_index, vector_index


##--------------------------------------------------------------------------------------------------------------------

def create_summary_and_faq(config):
    # Create Summary
    notify_app = config.notify_app
    summary = get_summary(
        config=config
    )

    if config.model_type.startswith('claude'):
        cooldown_timer(90)

    if notify_app:
        notify_app.send_progress(progress=notify_app.payload['progress'] + 20)

    # Create FAQ
    faq = get_FAQ(
        config=config
    )

    return summary, faq


##--------------------------------------------------------------------------------------------------------------------

def process_document(config : ProcessingConfig):
    """
    Create nodes without structure, create list index, vector index, summary and FAQ
    """
    # Create Nodes and Structure
    notify_app = config.notify_app
    if notify_app:
        notify_app.send_progress(progress=20)

    nodes_status = get_chunks_offline_content(
        config=config
    )

    with open(f"{base_path}/{config.client}/{config.project_id}/uploaded_files/{config.filename}/nodes_binary", 'rb') as fp:
        nodes = pickle.load(fp)

    print("Number of Nodes", len(nodes))
    list_index_status, vector_index_status, summary_status, faq_status = None, None, None, None
    if len(nodes) == 1:
        print("Only 1 node, processing only summary and FAQ")
        notify_app.send_progress(progress=notify_app.payload['progress'] + 40)
        summary_status, faq_status = create_summary_and_faq(
            config=config
        )

    elif 5 >= len(nodes) > 1:
        print("Less than equal to 5 nodes, executing legacy method")
        # Create partial functions with fixed arguments
        notify_app.send_progress(progress=notify_app.payload['progress'] + 20)
        list_vector_task = partial(
            create_list_and_vector_index,
            config=config
        )

        # Create partial function for summary and FAQ
        summary_faq_task = partial(
            create_summary_and_faq,
            config=config
        )

        # Using ThreadPoolExecutor for better interface and resource management
        with ThreadPoolExecutor(max_workers=2) as executor:
            # Submit both tasks to be executed in parallel
            list_vector_future = executor.submit(list_vector_task)
            summary_faq_future = executor.submit(summary_faq_task)

            # Wait for both to complete and get results
            list_index_status, vector_index_status = list_vector_future.result()
            notify_app.send_progress(progress=notify_app.payload['progress'] + 40)
            summary_status, faq_status = summary_faq_future.result()


    else:
        print("More than 5 nodes, executing fast-summarization method")
        # Create List Index
        if notify_app:
            notify_app.send_progress(progress=notify_app.payload['progress'] + 20)
        loop = asyncio.get_event_loop()
        list_index_status = loop.run_until_complete(get_listIndex(
            config=config
        ))

        # Create Vector Index and Summary in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as executor:
            # Submit summary task
            summary_future = executor.submit(
                get_summary,
                config=config
            )

            # Submit vector index task
            vector_future = executor.submit(
                get_vectorIndex,
                config=config
            )

            # Get results
            vector_index_status = vector_future.result()
            if notify_app:
                notify_app.send_progress(progress=notify_app.payload['progress'] + 20)
            summary_status = summary_future.result()

        # Create FAQ
        notify_app.send_progress(progress=notify_app.payload['progress'] + 20)
        faq_status = get_FAQ(
            config=config
        )

    return nodes_status, list_index_status, vector_index_status, summary_status, faq_status

##--------------------------------------------------------------------------------------------------------------------

# time_taken = {}

# start = time.time()

# nodes_status, list_index_status, vector_index_status, summary_status, faq_status = process_document(
#     client = client,
#     project_id = project_id,
#     filename = "Modelling Viewership Data.pdf",
#     model_type = model_type,
#     model_type_low_cost = model_type_low_cost,
#     api_key = openai_api_key,
#     s3_bucket_name = s3_bucket_name,
#     aws_access_key = aws_access_key,
#     aws_secret_access_key = aws_secret_access_key,
#     download_from_s3 = False,
#     upload_to_s3 = False
# )

# time_taken = time.time() - start
# print(time_taken)



