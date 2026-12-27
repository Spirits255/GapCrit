"""Teacher transport reused by K=4 collection."""
import hashlib, json, os, socket, ssl, time, urllib.error, urllib.request, uuid
from pathlib import Path
from magents_paircoder.ct_baselines.config import ROOT, MODEL as DEFAULT_MODEL, DATASET as DEFAULT_TRAIN

DEFAULT_TEACHER_TIMEOUT = 240.0
DEFAULT_TEACHER_MAX_TOKENS = 4096
TEACHER_EDP_TEMPERATURE = 1.0
DEFAULT_SECRET = Path(os.environ.get("MINIMAX_KEY_FILE", ROOT / ".secrets/minimax_api_key"))


class FinalV4TeacherClient:
    """Minimal OpenAI-compatible client with sanitized retry handling."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = DEFAULT_TEACHER_TIMEOUT,
        max_tokens: int = DEFAULT_TEACHER_MAX_TOKENS,
    ):
        if not base_url.startswith(("https://", "http://")) or not api_key or not model:
            raise ValueError("Teacher endpoint, credential and model are required")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("Teacher API total token budget must be a positive integer")
        self.max_tokens = max_tokens
        self.ssl_context = _trusted_ssl_context()

    def __call__(self, stage: str, messages: list) -> dict:
        if stage not in ("teacher_edp", "teacher_final"):
            raise ValueError("unknown Teacher generation stage")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": TEACHER_EDP_TEMPERATURE if stage == "teacher_edp" else 0.8,
            "top_p": 1.0,
            "max_tokens": self.max_tokens,
            "reasoning_split": True,
        }
        if stage == "teacher_edp":
            body["response_format"] = {"type": "json_object"}
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error = None
        attempts_made = 0
        for retry in range(3):
            attempts_made = retry + 1
            request = urllib.request.Request(
                self.url,
                data=payload,
                headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",},
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout, context=self.ssl_context
                ) as response:
                    raw = response.read(4 * 1024 * 1024 + 1)
                    if len(raw) > 4 * 1024 * 1024:
                        raise ValueError("Teacher response exceeded the safety size limit")
                    envelope = json.loads(raw.decode("utf-8"))
                choice = envelope.get("choices", [{}])[0]
                message = choice["message"]
                text = message.get("content")
                if (not isinstance(text, str) or not text.strip()) and choice.get(
                    "finish_reason"
                ) != "length":
                    last_error = "empty content without length termination"
                    if retry == 2:
                        break
                else:
                    # A length-terminated reasoning-only response is a real truncated
                    # generation. Archive it once; never substitute reasoning or retry
                    # to sample a more favorable output under the same logical request.
                    return {
                        "text": text if isinstance(text, str) else "",
                        "finish_reason": choice.get("finish_reason"),
                        "usage": envelope.get("usage", {}),
                        "raw_response": envelope,
                        "physical_calls": attempts_made,
                        "request_max_tokens": self.max_tokens,
                        "request_temperature": body["temperature"],
                    }
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                last_error = "HTTP %d" % exc.code
                if not retryable or retry == 2:
                    break
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                last_error = type(exc).__name__
                if retry == 2:
                    break
            time.sleep(min(2 ** retry, 4))
        raise RuntimeError(
            "Teacher request failed after %d physical call(s) (%s)"
            % (attempts_made, last_error or "unknown")
        )


def _trusted_ssl_context() -> ssl.SSLContext:
    candidates = (
        os.environ.get("SSL_CERT_FILE", ""),
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/certs/ca-certificates.crt",
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _read_secret(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise ValueError("Teacher secret file is missing")
    if path.stat().st_mode & 0o077:
        raise ValueError("Teacher secret file must not be group/world readable")
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("Teacher secret file is empty")
    return key
