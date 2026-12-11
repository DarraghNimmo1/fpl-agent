"""LLM clients with one method: complete_json(system, user) -> str.

LlamaCpp   a quantised Llama 3.2 3B running on CPU inside AWS Lambda (llama.cpp).
           No API, no per-token bill; Lambda's free allowance covers it.
Bedrock    hosted Llama via the Converse API, for when the account is allowed to use it.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)


class LlamaCpp:
    def __init__(self, model_path: str | Path, n_ctx: int = 4096, n_threads: int | None = None):
        from llama_cpp import Llama  # imported here so the rest of the package doesn't need it

        start = time.time()
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx,
                         n_threads=n_threads or os.cpu_count(), verbose=False)
        self.name = Path(model_path).stem
        log.info("Loaded %s in %.1fs", self.name, time.time() - start)

    def complete_json(self, system: str, user: str) -> str:
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=400,
            response_format={"type": "json_object"},  # grammar-constrained: always valid JSON
        )
        return out["choices"][0]["message"]["content"]


class Bedrock:
    def __init__(self, model_id: str = "us.meta.llama3-3-70b-instruct-v1:0",
                 region: str = "us-east-1", client=None):
        import boto3

        self.client = client or boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id
        self.name = model_id

    def complete_json(self, system: str, user: str) -> str:
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 400, "temperature": 0.0},
        )
        return resp["output"]["message"]["content"][0]["text"]
