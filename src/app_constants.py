from enum import Enum

# File type categories
UNSTRUCTURED = "unstructured"
STRUCTURED = "structured"
EXCEL = "excel"
URL = "url"
DB = "db"
AUDIO = "audio"
YOUTUBE = "youtube"
GOOGLE_DRIVE = "google-drive"
COPY_PASTE = "copy-paste"

# Allowed file extensions
ALLOWED_EXTENSIONS = set(["txt", "pdf", "doc", "ppt", "docx", "pptx"])
CSV_ALLOWED_EXTENSIONS = set(["csv"])
EXCEL_ALLOWED_EXTENSIONS = set(["xlsx"])
AUDIO_ALLOWED_EXTENSIONS = set(["m4a", "mp3", "wav", "mp4"])

# GPT Model types
GPT_3 = "gpt-3.5-turbo-1106"
GPT_4 = "gpt-4-1106-preview"
GPT_4O = "gpt-4.1-2025-04-14"
GPT_40MINI = "gpt-4.1-mini-2025-04-14"
GPT_EMBEDDING = "text-embedding-ada-002"

# GEMINI Model types
GEMINI_PRO = "gemini-1.5-pro"
GEMINI_FLASH = "gemini-2.0-flash"

#Claude Model types
CLAUDE_SONNET = "claude-3-7-sonnet-20250219"
CLAUDE_HAIKU = "claude-3-5-haiku-20241022"

# Database types
MYSQL = "mysql"
SNOWFLAKE = "snowflake"

# CORS headers
CORS_EXPOSE_HEADERS = [
    "X-File-Type",
    "X-File-Ext-Type",
    "Content-Disposition",
    "X-File-Sheet-Name",
]

class DocumentAction:
    FileIngestion = "file_ingestion"
    ChatQA = "chat_qa"

class DocumentTask:
    ProcessUnstructured = "process_unstructured"
    ProcessStructured = "process_structured"
    ProcessDatabase = "process_database"
    ChatSummary = "chat_summary"

CONTENT_BASE_PATH = "/tmp/content"
STATIC_FILES_PATH = "/tmp/static_files"
FONTS_FILES_PATH = "/var/task/fonts/DejaVuSans.ttf"
FONT_TMP = "/tmp/fonts/DejaVuSans.ttf"

ENV_FILE_PATH = "./content/environments"
MAX_RECORDS_FOR_STRUCTURED = 200

RESPONSE_JSON_SCHEMA = {
    "title": "response",
    "description": "response to give to user",
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "the final answer in plain text ONLY",
        },
        "pointers": {
            "type": "array",
            "items": {
                "type": "string",
                "description": "any key/important text block, quoted verbatim, from the reference texts that was used to create the response. The text block should be quoted verbatim, with the exact case for every letter and the exact spaces-punctuations-newline characters.",
            },

        },
    },
    "required": ["response", "pointers"],
}

QUESTIONNAIRE_SCHEMA_WITH_ANSWERS = {
    "title": "questionnaire_response",
    "description": "questionnaire to be generated upon the provided text",
    "type": "object",
    "properties": {
        "questionnaire": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "an appropriate question/FAQ based on the text"
                    },
                    "answer": {
                        "type": "string",
                        "description": "answer to the question"
                    },
                    "line_number": {
                        "type": "string",
                        "description": "Lines from where the answer has been written. To be provided as - Lines <list of line numbers used to answer question>... no extra words/keywords"
                    },
                    "page_number": {
                        "type": "string",
                        "description": "page number from where the question-answer has been written. To be provided as - Page <#>... no extra words/keywords"
                    },
                }
            },

        },
    },
    "required": ["response", "pointers"],
}

QUESTIONNAIRE_SCHEMA_WITHOUT_ANSWERS = {
    "title": "questionnaire_response",
    "description": "questionnaire to be generated upon the provided text",
    "type": "object",
    "properties": {
        "questionnaire": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "an appropriate question/FAQ based on the text"
                    },
                    "page_number": {
                        "type": "string",
                        "description": "page number from where the question has been written. To be provided as - Page <#>... no extra words/keywords"
                    },
                }
            },

        },
    },
    "required": ["response", "pointers"],
}

CLEAN_TRANSCRIPT_SCHEMA = {
    "title": "clean_transcript",
    "description": """Review the transcript to check for the following issues
      - Spelling Mistakes
      - Punctuation Errors, especially line breaks at wrong places
      - Wrong Order of Speakers """,
    "type": "object",
    "properties": {
        "clean_transcript": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "description": "Speaker label in format spk_*",
                    },
                    "content": {
                        "type": "string",
                        "description": "Continuous transcript of speaker",
                    },
                }
            },

        },
    },
    "required": ["label", "content"],
}


class HighLightType(Enum):
    USER = "user"
    SOURCE = "source"

    def __str__(self):
        return self.value


