import sys

# Windows конзола (cp1252) паѓа на кирилица во print/логови -> секогаш UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, ValueError):
        pass
