"""python -m eqrole.server [--host 0.0.0.0] [--port 8000] [--ssl-certfile cert.pem --ssl-keyfile key.pem]"""

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="高情商角色扮演助手 Web 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--ssl-certfile")
    ap.add_argument("--ssl-keyfile")
    args = ap.parse_args()
    uvicorn.run("eqrole.server.app:create_app", factory=True, host=args.host, port=args.port, reload=args.reload,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile)


if __name__ == "__main__":
    main()
