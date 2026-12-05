"""The single place where the LLM provider is chosen.

The pipeline never talks to a model vendor directly; it receives an ``LLMInterface``.
neo4j-graphrag's ``OpenAILLM`` accepts a ``base_url``, so the same class serves both a
local vLLM server (which exposes an OpenAI-compatible API) and a hosted API. That is why
there is a factory here and not an abstraction layer.
"""

from __future__ import annotations

import logging
import json
import os
import time
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from neo4j_graphrag.llm import LLMInterface, OpenAILLM
from neo4j_graphrag.utils.rate_limit import RetryRateLimitHandler

logger = logging.getLogger(__name__)

DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"


class RuntimeDeadlineExceeded(TimeoutError):
    """No new model call may start after the experiment deadline."""

    stop_reason = "runtime_deadline"


class InputTokenBudgetExceeded(RuntimeError):
    """The next LLM request would exceed the configured tokenizer-counted budget."""

    stop_reason = "token_budget"


class TransactionTokenLimitExceeded(RuntimeError):
    """An aligned document hit its execution ceiling before the next request."""

    stop_reason = "transaction_budget"


class InputBudgetLLM:
    """LLM proxy that counts configured-model input tokens before each request."""

    _schain_input_budget = True

    def __init__(self, llm, reserve_input_tokens, *, tokenizer, tokenizer_model: str,
                 strict_template=False, record_response=None, observer=None, context_window=None):
        self._schain_wrapped_llm = llm
        self.reserve_input_tokens = reserve_input_tokens
        self.tokenizer = tokenizer
        self.tokenizer_model = tokenizer_model
        self.strict_template = strict_template
        self.record_response = record_response
        self.observer = observer
        self.context_window = context_window

    def __getattr__(self, name):
        return getattr(self._schain_wrapped_llm, name)

    @staticmethod
    def estimate_input_tokens(args, kwargs, *, tokenizer, chat_template_kwargs=None,
                              strict_template=False) -> int:
        prompt = args[0] if args else kwargs.get("input", "")
        history = args[1] if len(args) > 1 else kwargs.get("message_history")
        system = args[2] if len(args) > 2 else kwargs.get("system_instruction")

        messages = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        if isinstance(history, dict):
            history = [history]
        input_messages = prompt if isinstance(prompt, list) else ()
        for message in [*(history or ()), *input_messages]:
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content", "")
            else:
                role = getattr(message, "role", "user")
                content = getattr(message, "content", str(message))
            role = getattr(role, "value", role)
            messages.append({"role": str(role), "content": str(content)})
        if not isinstance(prompt, list):
            messages.append({"role": "user", "content": str(prompt)})

        if getattr(tokenizer, "chat_template", None):
            try:
                return len(tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    **(chat_template_kwargs or {}),
                ))
            except Exception as error:  # fall back to the same tokenizer's serialized request
                if strict_template:
                    raise ValueError("configured tokenizer could not render the chat request") from error
                logger.warning("model chat-template tokenization failed; using serialized prompt tokens: %s", error)
        elif strict_template:
            raise ValueError("benchmark requires a tokenizer with a chat template")
        serialized = json.dumps(messages, ensure_ascii=False, default=str)
        return len(tokenizer.encode(serialized, add_special_tokens=True))

    def count_text_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def input_context_limit_tokens(self) -> int | None:
        context_length = int(getattr(self.tokenizer, "model_max_length", 0) or 0)
        if self.context_window:
            context_length = min(context_length, self.context_window) if context_length else self.context_window
        if not 0 < context_length < 1_000_000_000:
            return None
        output_tokens = int((getattr(self, "model_params", {}) or {}).get("max_tokens", 0) or 0)
        return max(0, context_length - output_tokens)

    def count_request_tokens(self, args, kwargs) -> int:
        parameters = getattr(self._schain_wrapped_llm, "model_params", {}) or {}
        extra_body = parameters.get("extra_body") or {}
        template_kwargs = extra_body.get("chat_template_kwargs") or {}
        return self.estimate_input_tokens(
            args, kwargs, tokenizer=self.tokenizer,
            chat_template_kwargs=template_kwargs,
            strict_template=self.strict_template,
        )

    def _begin_request(self, args, kwargs):
        tokens = self.count_request_tokens(args, kwargs)
        limit = self.input_context_limit_tokens() if self.context_window else None
        if limit is not None and tokens > limit:
            raise ValueError(f"model request has {tokens} input tokens, above the configured context allowance {limit}")
        request_index = self.reserve_input_tokens(tokens)
        if self.observer:
            self.observer("model_started", request_index=request_index, input_tokens=tokens,
                          phase=getattr(self, "benchmark_phase", "unassigned"),
                          prompt=str(args[0] if args else kwargs.get("input", "")))
        return request_index, time.monotonic()

    def _finish_request(self, request, response=None, error=None):
        if self.observer:
            index, started = request
            self.observer("model_finished", request_index=index, duration_seconds=time.monotonic() - started,
                          error=type(error).__name__ if error else None,
                          response=getattr(response, "content", None))

    def _record_request_failure(self, request, error):
        self._finish_request(request, error=error)
        if self.observer and isinstance(error, Exception) and not getattr(error, "stop_reason", None):
            # Provider error messages can include request credentials or private endpoint URLs.
            cause = error.__cause__ or error.__context__ or error
            status = getattr(cause, "status_code", None)
            tag = f" HTTP {status}" if isinstance(status, int) else ""
            raise RuntimeError(f"model request failed ({type(cause).__name__}{tag})") from None

    def invoke(self, *args, **kwargs):
        request = self._begin_request(args, kwargs)
        try:
            response = self._schain_wrapped_llm.invoke(*args, **kwargs)
        except BaseException as error:
            self._record_request_failure(request, error)
            raise
        if self.record_response is not None:
            self.record_response(response)
        self._finish_request(request, response=response)
        return response

    async def ainvoke(self, *args, **kwargs):
        request = self._begin_request(args, kwargs)
        try:
            response = await self._schain_wrapped_llm.ainvoke(*args, **kwargs)
        except BaseException as error:
            self._record_request_failure(request, error)
            raise
        if self.record_response is not None:
            self.record_response(response)
        self._finish_request(request, response=response)
        return response


@lru_cache(maxsize=4)
def load_tokenizer(model_name: str, *, local_files_only=False):
    """Load the tokenizer that matches the model configured for the EXPAND run."""
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "token-budgeted EXPAND requires transformers; install the server or adaptive extra"
        ) from error
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True) if local_files_only else AutoTokenizer.from_pretrained(model_name)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"could not load the configured model tokenizer {model_name!r}"
        ) from error


def _public_endpoint(url: str | None) -> str | None:
    if not url:
        return url
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))
    except ValueError:
        return "<configured endpoint>"


class MeasuredLLM:
    """Transparent per-document API-call meter, including failed calls.

    Counts application invocations, not hidden HTTP attempts. The production client
    explicitly disables layered SDK/rate-handler retries by default below.
    """

    def __init__(
        self,
        llm,
        metrics: dict[str, Any],
        deadline: float | None = None,
        audit=None,
    ) -> None:
        self._schain_wrapped_llm = llm
        self.metrics = metrics
        self.stage = "extraction"
        self.deadline = deadline
        self.audit = audit

    def __getattr__(self, name):
        return getattr(self._schain_wrapped_llm, name)

    def _begin(self) -> tuple[str, float]:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.metrics["stop_reason"] = "runtime_deadline"
            raise RuntimeDeadlineExceeded("runtime deadline reached before model call")
        stage = self.stage
        self.metrics["llm_calls"] = self.metrics.get("llm_calls", 0) + 1
        counts = self.metrics.setdefault("llm_calls_by_stage", {})
        counts[stage] = counts.get(stage, 0) + 1
        return stage, time.monotonic()

    def _finish(self, stage: str, started: float) -> None:
        times = self.metrics.setdefault("llm_seconds_by_stage", {})
        times[stage] = round(times.get(stage, 0.0) + time.monotonic() - started, 4)

    @staticmethod
    def _audit_request(args, kwargs) -> dict[str, Any]:
        """Describe the real invocation boundary without reconstructing a prompt."""
        return {
            "input": args[0] if args else kwargs.get("input"),
            "message_history": (
                args[1] if len(args) > 1 else kwargs.get("message_history")
            ),
            "system_instruction": (
                args[2] if len(args) > 2 else kwargs.get("system_instruction")
            ),
            "keyword_arguments": {
                key: value for key, value in kwargs.items()
                if key not in {"input", "message_history", "system_instruction"}
            },
        }

    def invoke(self, *args, **kwargs):
        stage, started = self._begin()
        audit_started = None
        if self.audit is not None and self.audit.enabled:
            audit_started = self.audit.llm_started(
                stage=stage,
                request=self._audit_request(args, kwargs),
                model=getattr(self, "model_name", None),
                parameters=getattr(self, "model_params", None),
            )
        try:
            response = self._schain_wrapped_llm.invoke(*args, **kwargs)
            if audit_started is not None:
                self.audit.llm_finished(
                    stage=stage,
                    started=audit_started,
                    response=response,
                )
            return response
        except Exception as error:
            if audit_started is not None:
                self.audit.llm_finished(
                    stage=stage,
                    started=audit_started,
                    error=error,
                )
            raise
        finally:
            self._finish(stage, started)

    async def ainvoke(self, *args, **kwargs):
        stage, started = self._begin()
        audit_started = None
        if self.audit is not None and self.audit.enabled:
            audit_started = self.audit.llm_started(
                stage=stage,
                request=self._audit_request(args, kwargs),
                model=getattr(self, "model_name", None),
                parameters=getattr(self, "model_params", None),
            )
        try:
            response = await self._schain_wrapped_llm.ainvoke(*args, **kwargs)
            if audit_started is not None:
                self.audit.llm_finished(
                    stage=stage,
                    started=audit_started,
                    response=response,
                )
            return response
        except Exception as error:
            if audit_started is not None:
                self.audit.llm_finished(
                    stage=stage,
                    started=audit_started,
                    error=error,
                )
            raise
        finally:
            self._finish(stage, started)


def llm_is_configured(config: dict[str, Any]) -> bool:
    """True when an endpoint is reachable in principle; used to skip integration tests."""
    llm_config = config.get("llm", {})
    if llm_config.get("provider") == "api":
        return bool(os.environ.get("LLM_API_KEY"))
    return bool(llm_config.get("base_url") or os.environ.get("LLM_API_BASE_URL"))


def build_llm(config: dict[str, Any]) -> LLMInterface:
    """Build the LLM client described by the ``llm:`` config block."""
    llm_config = config.get("llm", {})
    provider = llm_config.get("provider", "local")
    model = llm_config.get("model")
    if not model:
        raise ValueError("llm.model is not set in the config file")

    model_params: dict[str, Any] = {"temperature": llm_config.get("temperature", 0.0)}
    if llm_config.get("max_tokens") is not None:
        max_tokens = int(llm_config["max_tokens"])
        if max_tokens <= 0:
            raise ValueError("llm.max_tokens must be positive")
        model_params["max_tokens"] = max_tokens
    client_retries = int(llm_config.get("client_max_retries", 0))
    rate_attempts = int(llm_config.get("rate_limit_max_attempts", 1))
    if client_retries < 0 or rate_attempts < 1:
        raise ValueError("LLM retry limits must be non-negative retries / positive attempts")

    # JSON mode makes the server guarantee parseable JSON. It is set independently of
    # structured_output: Prompt 1's schema-constrained path passes its own response_format
    # and drops this one, but Prompt 2 is a plain call and would otherwise be left
    # unconstrained when structured_output is on.
    if llm_config.get("json_mode", True):
        model_params["response_format"] = {"type": "json_object"}

    if provider == "local":
        base_url = (
            llm_config.get("base_url")
            or os.environ.get("LLM_API_BASE_URL")
            or DEFAULT_VLLM_BASE_URL
        )
        # vLLM requires a key to be present but ignores its value.
        api_key = os.environ.get("LLM_API_KEY") or "EMPTY"
        # Qwen instruct/non-thinking behaviour is requested through the chat template,
        # which vLLM exposes via extra_body. This is vLLM-specific, so it is not sent to
        # hosted APIs below.
        if llm_config.get("backend", "vllm") == "vllm" and not llm_config.get("enable_thinking", False):
            model_params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    elif provider == "api":
        base_url = llm_config.get("base_url") or os.environ.get("LLM_API_BASE_URL")
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            raise ValueError(
                "llm.provider is 'api' but LLM_API_KEY is not set in the environment"
            )
    else:
        raise ValueError(f"unknown llm.provider {provider!r}; expected 'local' or 'api'")

    logger.info(
        "llm provider=%s model=%s base_url=%s json_mode=%s structured_output=%s",
        provider, model, _public_endpoint(base_url),
        "response_format" in model_params, llm_config.get("structured_output", False),
    )
    logger.info("llm request timeout=%ss max_tokens=%s SDK retries=%d rate attempts=%d",
                llm_config.get("request_timeout_seconds", 120),
                model_params.get("max_tokens", "server default"), client_retries, rate_attempts)
    return OpenAILLM(
        model_name=model,
        model_params=model_params,
        base_url=base_url,
        api_key=api_key,
        timeout=llm_config.get("request_timeout_seconds", 120),
        max_retries=client_retries,
        rate_limit_handler=RetryRateLimitHandler(max_attempts=rate_attempts),
    )
