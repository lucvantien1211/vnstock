import requests
import traceback
from dotenv import load_dotenv
import os

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(CUR_DIR, ".env"))

TELEGRAM_CHAT_ID = int(os.getenv('TELEGRAM_CHAT_ID', '-1003012870270'))
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN', '')
THREAD_ID = int(os.getenv('THREAD_ID', '8127'))

maxDataLen = 1000

def truncate_data(data):
    d = f'{data}'
    if len(d) > maxDataLen:
        return f'{d[:maxDataLen]} ...'

    return d

def send_telegram_error(error_message):
    try:
        url = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage'
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "message_thread_id": THREAD_ID,
            "text": error_message,
            "parse_mode": "HTML"
        }
        requests.post(url, data=data)
    except Exception as e:
        print(f"Error sending Telegram message: {e}")
        traceback.print_exc()

# send_telegram_error(f'retest with env dir - {CUR_DIR}')