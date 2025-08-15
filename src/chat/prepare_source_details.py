import os

from src.app_constants import MYSQL, SNOWFLAKE, STRUCTURED, EXCEL, DB, UNSTRUCTURED, URL, COPY_PASTE, YOUTUBE, \
    GOOGLE_DRIVE, AUDIO
from src.encryption import decryption, encryption
from src.models.audio_file_manager import AudioFileManager
from src.models.copy_paste_manager import CopyPasteManager
from src.models.csv_file_manager import CsvFileManager
from src.models.db_manager import DBManager
from src.models.excel_file_manager import ExcelFileManager
from src.models.file_manager import FileManager
from src.models.google_drive_manager import GoogleDriveManager
from src.models.snowflake_manager import SnowflakeManager
from src.models.sql_manager import SQLManager
import urllib.parse as urlparse

from src.models.url_manager import UrlManager
from src.models.youtube_file_manager import YoutubeFileManager


def quote_password(unquote_password):
    password = urlparse.quote(unquote_password)

    return password

def validate_params(db_details):
    missing = [key for key, value in db_details.items() if value is None]

    if missing:
        raise ValueError(f"For DB uri, following arguments must be provided: {', '.join(missing)}.")

def get_snowflake_uri(db_details):
    validate_params(db_details)

    decrypted_password = quote_password(db_details['password'])

    return f'snowflake://{db_details["user"]}:{decrypted_password}@{db_details["account"]}/{db_details["database"]}/{db_details["schema"]}?warehouse={db_details["warehouse"]}'

def get_mysql_uri(db_details):
    validate_params(db_details)
    decrypted_password = quote_password(db_details['password'])
    return  f"mysql+pymysql://{db_details['username']}:{decrypted_password}@{db_details['host']}:{db_details['port']}/{db_details['database']}"


def get_db_source_detail(session, file: FileManager)->(str, str):
    db_item = session.query(DBManager).filter_by(id=file.ext_id).first()
    if db_item is None:
        raise Exception(f"Not Found DB record for file_id - {file.id}")
    if db_item.db_type == MYSQL:
        sql_item = session.query(SQLManager).filter_by(id=db_item.ext_id).first()
        table_name = decryption(sql_item.table_name)
        db_details = {
            "username": decryption(sql_item.username),
            "password": decryption(sql_item.password),
            "db_type": MYSQL,
            "host": decryption(sql_item.ip),
            "port": decryption(sql_item.port),
            "database": decryption(sql_item.database),
        }

        file_data = {
            'filename': file.internal_name,
            'displayname': file.file_name,
            'filetype': DB,
            'db_type': db_item.db_type,
            'extid': file.ext_id,
            'id': file.id,
            'source_db_uri': get_mysql_uri(db_details),
            'tablename': table_name
        }

        return file_data

    elif db_item.db_type == SNOWFLAKE:
        snowflake_item = session.query(SnowflakeManager).filter_by(
            id=db_item.ext_id
        ).first()
        table_name = decryption(snowflake_item.table_name)

        db_details = {
            "account": decryption(snowflake_item.account),
            "user": decryption(snowflake_item.user),
            "password": decryption(snowflake_item.password),
            "db_type": SNOWFLAKE,
            "warehouse": decryption(snowflake_item.warehouse),
            "database": decryption(snowflake_item.database),
            "schema": decryption(snowflake_item.schema)
        }

        file_data = {
            'filename': file.internal_name,
            'displayname': file.file_name,
            'filetype': DB,
            'db_type': db_item.db_type,
            'extid': file.ext_id,
            'id': file.id,
            'source_db_uri': get_snowflake_uri(db_details),
            'tablename': table_name
        }

        return file_data

    else:
        raise Exception(f'Unknown DB Type for file - {file.id}')


def get_csv_source_details(session, file:FileManager):

    csv_item = session.query(CsvFileManager).filter_by(
        id=file.ext_id
    ).first()

    if csv_item is None:
        raise Exception(f"Not Found CSVManager record for file_id - {file.id}")

    file_data = {
        "id": file.id,
        "extid": file.ext_id,
        "displayname": file.file_name,
        "tablename": csv_item.table_name,
        "filetype": file.type,
        'source_db_uri': os.getenv('DB_URI')
    }

    return file_data

def get_excel_source_details(session, file:FileManager):

    excel_item = session.query(ExcelFileManager).filter_by(
        id=file.ext_id
    ).first()

    if excel_item is None:
        raise Exception(f"Not Found ExcelManager record for file_id - {file.id}")

    file_data = {
         "id": file.id,
        "extid": file.ext_id,
        "displayname": file.file_name,
        "tablename": excel_item.table_name,
        "filetype": file.type,
        'source_db_uri': os.getenv('DB_URI')
    }

    return file_data

def prepare_structured_documents(session, file_ids):
    files_data = []
    for file_id in file_ids:
        file = session.query(FileManager).filter_by(id=file_id).first()

        if file is None:
            raise Exception(f"Not Found File for file_id - {file_id}")


        if file.type == DB:
            file_data = get_db_source_detail(session, file)
            files_data.append(file_data)

        if file.type == STRUCTURED:
            file_data = get_csv_source_details(session, file)
            files_data.append(file_data)

        elif file.type == EXCEL:
            file_data = get_excel_source_details(session, file)
            files_data.append(file_data)


    return files_data


def prepare_unstructured_document(session, file_data):
    file_id = file_data['id']
    file = session.query(FileManager).filter_by(id=file_id).first()

    if file is None:
        raise Exception(f"Not Found File for file_id - {file_id}")


    if file.type == UNSTRUCTURED:
        file_data.update(
            {
                "filename": file.internal_name,
                "displayname": file.file_name,
                "filetype": UNSTRUCTURED
            }
        )

    elif file.type == URL:
        url_item = session.query(UrlManager).filter_by(
            id=file.ext_id
        ).first()

        file_data.update(
            {
                "filename": url_item.name,
                "displayname": url_item.displayname,
                "filetype": URL,
            }
        )

    elif file.type == COPY_PASTE:

        copy_paste_item = session.query(CopyPasteManager).filter_by(id=file.ext_id).first()

        file_data.update({
            "filename": copy_paste_item.name,
            "displayname": copy_paste_item.displayname,
            "filetype": COPY_PASTE
        })

    elif file.type == YOUTUBE:
        youtube_item =session.query(YoutubeFileManager).filter_by(id=file.ext_id).first()
        file_data.update({
                "filename": youtube_item.name,
                "displayname": youtube_item.displayname,
                "filetype": YOUTUBE
        })

    elif file.type == GOOGLE_DRIVE:
        google_drive_item = session.query(GoogleDriveManager).filter_by(id=file.ext_id).first()
        file_data.update({
            "filename": google_drive_item.name,
            "displayname": google_drive_item.displayname,
            "filetype": GOOGLE_DRIVE,
        })

    elif file.type == AUDIO:
        audio_item = session.query(AudioFileManager).filter_by(id=file.ext_id).first()
        file_data.update({
            "filename": audio_item.name,
            "displayname": audio_item.displayname,
            "filetype": AUDIO,
        })

    else:
        raise Exception(f"Unknown File Type for file - {file.id}")

    return file_data