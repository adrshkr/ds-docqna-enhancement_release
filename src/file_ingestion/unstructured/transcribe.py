import os
import time
import traceback

import boto3
import json

from langchain_core.messages import HumanMessage, SystemMessage


from src.app_utils import chat_with_gpt

from src.app_constants import CONTENT_BASE_PATH, STATIC_FILES_PATH, CLEAN_TRANSCRIPT_SCHEMA

base_path = CONTENT_BASE_PATH
static_path = STATIC_FILES_PATH

def process_transcription(job_name, client, project_id, text_filename, model_type, api_key):
    region_name = os.environ['region_name']
    transcribe_client = boto3.client('transcribe',
                                     region_name=region_name
                                     )

    output_key = f'{client}/{project_id}/uploaded_files/{text_filename}/{job_name}.json'

    bucket_name = os.getenv("AWS_BUCKET_NAME")

    try:
        job_status = transcribe_client.get_transcription_job(TranscriptionJobName=job_name)

        if job_status['TranscriptionJob']['TranscriptionJobStatus'] == 'FAILED':
            print("Transcription job failed:", job_status['TranscriptionJob']['FailureReason'])
            raise ValueError("Transcription job failed:", job_status['TranscriptionJob']['FailureReason'])
        s3_resource = boto3.resource(
            "s3"
        )
        obj = s3_resource.Object(bucket_name, output_key)
        transcription_result = obj.get()['Body'].read().decode('utf-8')
        return convert_audio_json_to_text(client, project_id, text_filename, transcription_result, model_type, api_key)

    except Exception as e:
        traceback.print_exc()
        print("error convert_audio_file in")
        print(e)
        raise e

def convert_audio_file(client, project_id, text_filename, media_format,  model_type, api_key):
    try:
        region_name = os.environ['region_name']
        transcribe_client = boto3.client('transcribe',
             region_name=region_name
        )
        bucket_name = os.getenv("AWS_BUCKET_NAME")
        filename_without_ext = os.path.splitext(text_filename)[0]
        job_name = f'{filename_without_ext}'
        output_key=f'{client}/{project_id}/uploaded_files/{text_filename}/{job_name}.json'
        language_code = 'en-US'
        transcribe_settings = {
            'TranscriptionJobName':job_name,
            'LanguageCode': language_code,
            'MediaFormat': media_format,
            'Media': {
                'MediaFileUri': f's3://{bucket_name}/{client}/{project_id}/uploaded_files/{text_filename}/{filename_without_ext}.{media_format}'
            },
            'OutputBucketName': bucket_name,
            'OutputKey': output_key,
            'Settings': {
                'ShowSpeakerLabels': True,
                'MaxSpeakerLabels': 10
            }
        }
        # logger.info(transcribe_settings)
        transcribe_client.start_transcription_job(**transcribe_settings)
        while True:
            job_status = transcribe_client.get_transcription_job(TranscriptionJobName=job_name)
            if job_status['TranscriptionJob']['TranscriptionJobStatus'] in ['COMPLETED', 'FAILED']:
                print(job_status)
                break
            print("Transcription In Progress")
            time.sleep(10)
        if job_status['TranscriptionJob']['TranscriptionJobStatus'] == 'FAILED':
            print("Transcription job failed:", job_status['TranscriptionJob']['FailureReason'])
            raise ValueError("Transcription job failed:", job_status['TranscriptionJob']['FailureReason'])
        job_status['TranscriptionJob']['Transcript']['TranscriptFileUri']
        s3_resource = boto3.resource(
            "s3"
        )
        obj = s3_resource.Object(bucket_name, output_key)
        transcription_result = obj.get()['Body'].read().decode('utf-8')
        return convert_audio_json_to_text(client, project_id, text_filename, transcription_result, model_type, api_key)
    except Exception as e:
        traceback.print_exc()
        print("error convert_audio_file in")
        print(e)
        raise e

def convert_audio_json_to_text(client, project_id, file_name, data, model_type, api_key):
    try:
        parsed_data = json.loads(data)
        prev_label = None
        curr_line = ''

        if not os.path.exists(f'{base_path}/{client}/{project_id}/uploaded_files/{file_name}/'):
            os.makedirs(f'{base_path}/{client}/{project_id}/uploaded_files/{file_name}/')

        ## new json content file name
        json_file_name = f'audio-segment-{file_name}'.replace('.txt', '.json')
        text_file_path = f'{base_path}/{client}/{project_id}/uploaded_files/{file_name}/{file_name}'
        json_file_path = f'{base_path}/{client}/{project_id}/uploaded_files/{file_name}/{json_file_name}'

        # with open(json_file_path, 'w', encoding='utf-8') as file:
        #     print("--------------------------------------------------")
        #     print("writing the data to json file")
        #     file.write(data + '\n')

        # with open(text_file_path, 'w') as file:
        #   prev_label = None
        #   curr_line = ""
        #
        #   for segment in parsed_data["results"]["audio_segments"]:
        #       curr_label = segment["speaker_label"]
        #       transcript = segment["transcript"].strip()
        #
        #       if prev_label is None:
        #           prev_label = curr_label
        #           curr_line = f"{curr_label}: {transcript}"
        #       elif prev_label != curr_label:
        #           file.write(curr_line + '\n\n')
        #           curr_line = f"{curr_label}: {transcript}"
        #           prev_label = curr_label
        #       else:
        #           curr_line += " " + transcript
        #
        #   # Write the last line
        #   file.write(curr_line + '\n')

        # content = ''
        # with open(text_file_path, 'r') as file:
        #     content = file.read()

        speaker_map, transcription_content = parse_media_segments_with_speaker(parsed_data["results"]["audio_segments"])
        update_content, token_tracker = get_clean_transcript(transcription_content, model_type, api_key)

        transcript_txt = ''

        for item in update_content:
            transcript_txt += f"{item['label']} : {item['content']}" + '\n'
        # logger.info(update_content)
        with open(text_file_path, 'w', encoding='utf-8') as file:
            # updated_content = updated_content.replace("```", "")
            file.write(transcript_txt)

        s3_resource = boto3.resource(
            "s3"
        )

        bucket_name = os.getenv("AWS_BUCKET_NAME")
        s3_resource.Bucket(bucket_name).upload_file(
            text_file_path,
            f"{client}/{project_id}/uploaded_files/{file_name}/{file_name}",
        )

        with open(json_file_path, 'w', encoding='utf-8') as file:
            file.write(json.dumps({'speaker_map': speaker_map, 'transcript': transcription_content}))

        s3_resource = boto3.resource(
            "s3"
        )

        bucket_name = os.getenv("AWS_BUCKET_NAME")
        s3_resource.Bucket(bucket_name).upload_file(
            json_file_path,
            f"{client}/{project_id}/uploaded_files/{file_name}/{json_file_name}",
        )
        os.remove(json_file_path)

        return token_tracker
    except Exception as e:
        print("error convert_audio_json_to_text in")
        print(e)
        raise e

def parse_media_segments_with_speaker(segments):
    speaker_map = {}
    curr_label = None
    prev_label = None
    curr_content = None
    transcriptions = []
    for segment in segments:
      curr_label = segment["speaker_label"]
      transcript = segment["transcript"].strip()
      if prev_label is None:
          prev_label = curr_label
          speaker_map[curr_label] = curr_label
          curr_content = transcript
          # curr_line = f"{curr_label}: {transcript}"
      elif prev_label != curr_label:
          speaker_map[curr_label] = curr_label
          transcriptions.append({"label": prev_label, "content": curr_content})
          # file.write(curr_line + '\n\n')
          # curr_line = f"{curr_label}: {transcript}"
          curr_content = transcript
          prev_label = curr_label
      else:
          curr_content += "\n\n" + transcript

  # Write the last line
    speaker_map[curr_label] = curr_label
    transcriptions.append({"label": curr_label, "content": curr_content})
  # file.write(curr_line + '\n')
    return speaker_map, transcriptions


def get_clean_transcript(transcript_content, model_type, api_key):
  token_tracker = {}

  system_message = SystemMessage(
      content = f"""
      Given below is a transcript of an audio file

      Review the transcript to check for the following issues
      - Spelling Mistakes
      - Punctuation Errors, especially line breaks at wrong places
      - Wrong Order of Speakers

      Return a clean version of the transcript after removing the above issues
      In the process of removing the issues, feel free to put the necessary changes to punctuations and speaker orders 
      The transcript is present as continuous batch of speaker notes, in the order they were presented in actual audio. 
      Feel free to adjust/correct beginning and end of two consecutive batches.
      But make sure that the core content is untouched
      Return your output in prescribed json format, no other prefix or suffix text
      """
  )

  user_message = HumanMessage(
      content = f"""
      Here's the transcript, presented as continuous batch of speaker notes
      ```
      {transcript_content}
      ```
      """
  )

  messages = [system_message, user_message]

  try:
    messages, result, input_tokens, output_tokens = chat_with_gpt(messages = messages, temperature = 0, max_tokens = 32768, model_type = model_type, api_key = api_key, json_schema=CLEAN_TRANSCRIPT_SCHEMA)
    token_tracker.update(
        {
            "get_clean_transcript": {
                model_type: {"input_tokens":  input_tokens, "output_tokens": output_tokens}
            }
        }
    )
  except Exception as e:
    traceback.print_exc()
    time.sleep(10)
    try:
      messages, result, input_tokens, output_tokens = chat_with_gpt(messages = messages, temperature = 0, max_tokens = 32768, model_type = model_type, api_key = api_key, json_schema=CLEAN_TRANSCRIPT_SCHEMA)
      token_tracker.update(
        {
            "get_clean_transcript": {
                model_type: {"input_tokens":  input_tokens, "output_tokens": output_tokens}
            }
        }
      )
    except Exception as e:
       raise Exception(f"An error occurred while trying to get clean transcript from LLM: {str(e)}")

  return result['clean_transcript'], token_tracker

