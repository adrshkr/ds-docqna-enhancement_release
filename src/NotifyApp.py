import requests

from src.boto_util import send_sqs


class NotifyApp:
    def __init__(self, env, payload):
        self.payload = payload
        self.env = env

    def notify(self):
            send_sqs(payload=self.payload)

    def send_progress(self, progress, message='Document Processing'):
        self.payload['message'] = message
        self.payload['progress'] = progress

        self.notify()

    def send_result(self, result):
        self.payload['result'] = result
        self.payload['status'] = "COMPLETED"
        self.payload['progress'] = 100

        self.notify()


    def send_failure(self, message, traceback_str):
        self.payload['message'] = message
        self.payload['traceback'] = traceback_str
        self.payload['status'] = "FAILED"
        self.payload['progress'] = 0

        self.notify()
