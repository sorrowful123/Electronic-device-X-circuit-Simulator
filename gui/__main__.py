"""Start the local simulator with python3 -m gui."""

import argparse

from .server import create_server


def main():
    parser = argparse.ArgumentParser(description="Device Lab 與 Circuit Lab")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=3000, type=int)
    args = parser.parse_args()
    with create_server(args.host, args.port) as server:
        host, port = server.server_address
        print(f"Device Lab  http://{host}:{port}/  二維靜電 /plane  PN 接面 /pn  電路圖 /circuit  (Ctrl+C 結束)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
