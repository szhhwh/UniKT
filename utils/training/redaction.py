"""Credential stripping for values that reach logs and tracking tags.

Two shapes exist: a tracked URI (logged verbatim to the console) and arbitrary
text such as an SDK exception that echoes the request URL. Both can carry
inline HTTP basic-auth credentials, and ``run.log`` is uploaded as an artifact,
so an unredacted value leaves the machine.
"""

import re
from urllib.parse import urlsplit, urlunsplit

_USERINFO_RE = re.compile(r"(?<=://)[^/\s@]+@")


def redact_uri(uri: str) -> str:
    """Strip userinfo, query and fragment from a single URI.

    Plain URIs (DagsHub, a local sqlite path) are returned unchanged.

    Args:
        uri: Raw URI.

    Returns:
        URI safe to print.
    """
    parts = urlsplit(uri)
    if "@" not in parts.netloc and not parts.query and not parts.fragment:
        return uri
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def redact_credentials(text: str) -> str:
    """Strip ``user:TOKEN@`` userinfo from any URL embedded in ``text``.

    Args:
        text: Message that may contain a credentialed URL.

    Returns:
        Message with the userinfo removed.
    """
    return _USERINFO_RE.sub("", text)


__all__ = ["redact_credentials", "redact_uri"]
