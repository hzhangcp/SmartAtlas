"""网络恢复后自动续跑论文A独立测试；不在TLS中断时做无效API重试。"""
import socket
import ssl
import subprocess
import sys
import time

HOSTS = ["api.openai.com", "generativelanguage.googleapis.com"]
SLEEP_SECONDS = 300


def tls_ready(host):
    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=15) as raw:
            with context.wrap_socket(raw, server_hostname=host):
                return True
    except Exception as exc:
        print(f"{time.strftime('%F %T')} {host}: {type(exc).__name__}", flush=True)
        return False


def main():
    attempt = 0
    while True:
        if all(tls_ready(host) for host in HOSTS):
            attempt += 1
            print(f"{time.strftime('%F %T')} network ready; resume attempt {attempt}", flush=True)
            result = subprocess.run(
                [".venv/bin/python", "tools/a_independent_holdout.py", "--phase", "all"],
                env={**__import__("os").environ, "PYTHONPATH": "."},
            )
            if result.returncode == 0:
                print("Independent holdout completed", flush=True)
                return
            print(f"Pipeline exit {result.returncode}; will retry after network check", flush=True)
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
