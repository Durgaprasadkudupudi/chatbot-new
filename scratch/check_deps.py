
try:
    import flask
    import requests
    import sentence_transformers
    import faiss
    import numpy
    print("ALL_DEPENDENCIES_INSTALLED")
except ImportError as e:
    print(f"MISSING_DEPENDENCY: {e}")
