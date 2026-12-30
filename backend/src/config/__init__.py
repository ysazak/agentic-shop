import os

# Mem0 reads this when it is imported, so set it before any other module loads.
os.environ.setdefault("MEM0_TELEMETRY", "False")
