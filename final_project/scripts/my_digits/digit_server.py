"""
손글씨 패드 서버: 같은 Wi-Fi의 태블릿에서 draw.html에 접속해 숫자를 쓰면
이 폴더(my_digits)에 0.png ~ 9.png로 바로 저장한다.

실행:  python3 digit_server.py
종료:  Ctrl + C
"""
import os
import re
import socket
from http.server import HTTPServer, SimpleHTTPRequestHandler

PORT = 8790
HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=HERE, **kwargs)

    def do_POST(self):
        # /save/<숫자> 로 PNG를 받아 <숫자>.png로 저장 (그 외 경로는 거부)
        m = re.fullmatch(r"/save/([0-9])", self.path)
        length = int(self.headers.get("Content-Length", 0))
        if not m or not (0 < length < 5_000_000):
            self.send_error(400, "bad request")
            return
        data = self.rfile.read(length)
        if not data.startswith(b"\x89PNG"):
            self.send_error(400, "not a png")
            return
        path = os.path.join(HERE, f"{m.group(1)}.png")
        with open(path, "wb") as f:
            f.write(data)
        print(f"saved → {path}")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    print(f"태블릿 브라우저에서 접속: http://{lan_ip()}:{PORT}/draw.html")
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
