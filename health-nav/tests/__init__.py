import os

# Search asks the PeerLiv API whether posts are still visible, and cached answers are keyed by a
# version read from Qdrant. Unit tests must not make network calls; tests of those checks switch
# them on explicitly.
os.environ.setdefault("SEMANTIC_VALIDATE_POSTS", "false")
os.environ.setdefault("TRUSTED_KB_VERSION", "test")
os.environ.setdefault("TRACE_VERSION_LOOKUP_ENABLED", "false")
