import json
import os
import requests


class EventEmitter:
    def __init__(self, url: str):
        self.url = url

    #POST event metadata as a JSON form field and the clip as a multipart file upload
    #(nested lists can't be plain form fields, so the metadata is serialized to one string)
    def emit(self, data: dict, clip: bytes | None = None):
        files = {"clip": ("clip.mp4", clip, "video/mp4")} if clip else None
        try:
            response = requests.post(
                self.url,
                data={"metadata": json.dumps(data)},
                files=files,
                headers={"x-api-token": os.environ.get("token", "")},
                timeout=10,
            )
            response.raise_for_status()
            print("event emitted")
        except requests.RequestException as e:
            print(f"failed to emit event: {e}")
