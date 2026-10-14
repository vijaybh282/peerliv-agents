import os

# Search asks the PeerLiv API whether posts are still visible. Unit tests must not make network
# calls; tests of that check switch it on explicitly.
os.environ.setdefault("SEMANTIC_VALIDATE_POSTS", "false")
