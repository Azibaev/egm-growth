import argparse
from .server import main

p = argparse.ArgumentParser(prog="python -m egm.app", description="EGM Studio web-interfeysi")
p.add_argument("--port", type=int, default=8765)
p.add_argument("--no-browser", action="store_true", help="brauzerni avtomatik ochmaslik")
a = p.parse_args()
main(port=a.port, open_browser=not a.no_browser)
