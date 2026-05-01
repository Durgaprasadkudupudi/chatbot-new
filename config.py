"""Compatibility shim: re-export multimodal_rag.config as top-level `config`.

Some modules import `from config import ...` expecting a top-level module.
This shim keeps those imports working by re-exporting everything from
`multimodal_rag.config`.
"""
from multimodal_rag.config import *  # noqa: F401,F403
