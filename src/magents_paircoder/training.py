import hashlib


def _normalize_code(code: str) -> str:
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    lines = code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip()


def normalized_code_hash(code: str) -> str:
    """Hash code after the same normalization used by trajectory identities."""
    return hashlib.sha256(_normalize_code(code).encode("utf-8")).hexdigest()
