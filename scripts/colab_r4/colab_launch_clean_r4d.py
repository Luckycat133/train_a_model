"""Self-contained launch cell for the original notebook; do not Run all cells."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    import torch

    for key in (
        "R4_DEPLOYMENT_ID",
        "R4_DEPLOYMENT_SHA256",
        "R4_DRIVER_ID",
        "R4_DRIVER_SHA256",
        "R4_PARENT_FOLDER_ID",
    ):
        if not os.environ.get(key):
            raise RuntimeError("Missing private deployment input: " + key)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "当前没有免费GPU；保留数据和检查点，等既有每日15:00检查，不回退CPU大模型训练。"
        )
    if str(torch.__version__) != "2.14.1+cu130":
        raise RuntimeError("实际Torch版本变更，先核新环境，不能伪造旧指纹。")
    from google.colab import auth

    auth.authenticate_user()
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload

    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    root = Path("/content/classical-clean-r4b-20261212")
    root.mkdir(exist_ok=True)
    with (root / "bootstrap.lock").open("a+") as lock_r4d:
        fcntl.flock(lock_r4d, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def sha(path):
            with Path(path).open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        def download(file_id, name, expected):
            path = root / name
            if path.exists():
                if sha(path) != expected:
                    raise RuntimeError("已有控制文件不同，先核原作业，不覆盖：" + name)
                return path
            temp = path.with_suffix(path.suffix + ".partial")
            with temp.open("wb") as out:
                dl = MediaIoBaseDownload(
                    out, api.files().get_media(fileId=file_id), chunksize=8 << 20
                )
                done = False
                while not done:
                    _, done = dl.next_chunk(num_retries=3)
            if sha(temp) != expected:
                raise RuntimeError("控制文件SHA256不符：" + name)
            os.replace(temp, path)
            return path

        deployment = download(
            os.environ["R4_DEPLOYMENT_ID"],
            "deployment.json",
            os.environ["R4_DEPLOYMENT_SHA256"],
        )
        driver = download(
            os.environ["R4_DRIVER_ID"],
            "run_clean_stage_r4d.py",
            os.environ["R4_DRIVER_SHA256"],
        )
        operation = root / "operation-r4d.json"
        command = [
            sys.executable,
            str(driver),
            "--deployment",
            str(deployment),
            "--root",
            str(root),
            "--deployment-sha256",
            os.environ["R4_DEPLOYMENT_SHA256"],
            "--parent-folder-id",
            os.environ["R4_PARENT_FOLDER_ID"],
        ]
        if operation.exists():
            old = json.loads(operation.read_text())
            cmdfile = Path("/proc") / str(old.get("pid", -1)) / "cmdline"
            if (
                cmdfile.exists()
                and cmdfile.read_bytes().rstrip(b"\0").decode().split("\0") == command
            ):
                print("EXISTING_DRIVER_CONTINUE_OBSERVATION", old)
            else:
                raise RuntimeError(
                    "旧启动记录存在；由代理核对原PID/日志/Drive后恢复，不能重复启动。"
                    + str(operation)
                )
        else:
            with operation.open("x") as f:
                json.dump(
                    {
                        "state": "launch_intent_unresolved",
                        "command": command,
                        "created_unix": time.time(),
                    },
                    f,
                )
                f.flush()
                os.fsync(f.fileno())
            with (root / "driver.log").open("a") as log:
                process = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "PYTHONUNBUFFERED": "1",
                        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    },
                )
            temp = operation.with_suffix(".tmp")
            temp.write_text(
                json.dumps(
                    {
                        "state": "driver_started_no_optimizer_progress_claimed",
                        "pid": process.pid,
                        "command": command,
                        "log": str(root / "driver.log"),
                        "folder_id": json.loads(deployment.read_text())["folder_id"],
                    },
                    indent=2,
                )
                + "\n"
            )
            os.replace(temp, operation)
            print("CLEAN_R4D_DRIVER_STARTED", operation.read_text())
            print(
                "跟进同一driver及Drive完整checkpoint；状态准备完成不等于已完成GPU训练。"
            )


if __name__ == "__main__":
    main()
