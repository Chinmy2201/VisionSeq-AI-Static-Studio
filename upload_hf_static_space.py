"""Upload only the static VisionSeq Studio files to its Hugging Face Space."""

import os
from getpass import getpass
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError


PROJECT_DIR = Path(__file__).resolve().parent
SPACE_ID = "chinmyanand-hurukadli/visionseq-ai-static-studio"
SPACE_FILES = [
    "README.md",
    "index.html",
    "assets/styles.css",
    "assets/app.js",
]


def response_status(error: HfHubHTTPError) -> str:
    response = getattr(error, "response", None)
    return str(response.status_code) if response is not None else "unknown"


def main() -> int:
    missing_files = [
        filename
        for filename in SPACE_FILES
        if not (PROJECT_DIR / filename).is_file()
    ]
    if missing_files:
        print("Upload stopped; required static files are missing:")
        for filename in missing_files:
            print(f"  - {filename}")
        return 1


    token = os.environ.get("HF_TOKEN", "").strip()

    if not token:
        token = getpass("Hugging Face write token (input hidden): ").strip()

    if not token:
        print("Upload stopped; no token was entered.")
        return 1

    api = HfApi(token=token)

    try:
        api.repo_info(repo_id=SPACE_ID, repo_type="space")
    except HfHubHTTPError as error:
        status = response_status(error)
        if status == "404":
            print(
                f"Space {SPACE_ID} was not found. Create the public Static Space "
                "before uploading."
            )
        elif status in {"401", "403"}:
            print(
                "Hugging Face rejected the token. Check that it is valid and has "
                "write access to this Space."
            )
        else:
            print(f"Could not verify the Space (HTTP {status}).")
        return 1

    try:
        commit = api.upload_folder(
            folder_path=str(PROJECT_DIR),
            repo_id=SPACE_ID,
            repo_type="space",
            allow_patterns=SPACE_FILES,
            commit_message="Deploy VisionSeq Static Studio",
        )
    except ValueError as error:
        print(f"Space metadata validation failed: {error}")
        return 1
    except HfHubHTTPError as error:
        status = response_status(error)
        if status in {"401", "403"}:
            print(
                "Hugging Face rejected the upload. Check that the token has write "
                "access to this Space."
            )
        else:
            print(f"Upload failed (HTTP {status}).")
        return 1
    finally:
        token = ""
        api = None

    print(f"Upload complete: {commit.commit_url}")
    print(f"Space: https://huggingface.co/spaces/{SPACE_ID}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
