"""Notification delivery: console, file, Slack/Discord/generic webhooks, email. NOTIFICATION ONLY.

This is the one place outside the OAuth module that makes an outbound write (an HTTPS POST of a message to a
webhook you configured, or an SMTP send). :func:`_check_destination` refuses any broker host and any non-HTTPS
URL, so a misconfigured webhook can never be pointed at a trading API. Webhook URLs and SMTP credentials are
secrets: they are read from the environment variables named in settings, never from settings.yaml itself.
"""

from __future__ import annotations

import json
import os
import smtplib
import ssl
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from adesk.logging_setup import get_logger

log = get_logger(__name__)

#: destinations a notification may NEVER go to
FORBIDDEN_HOST_FRAGMENTS = ("tradestation",)          # every broker API path lives on a tradestation host


class UnsafeDestination(ValueError):
    pass


def _check_destination(url: str) -> str:
    u = urlparse(url or "")
    host = (u.hostname or "").lower()
    if u.scheme != "https" or not host:
        raise UnsafeDestination(f"webhook must be an https URL (got scheme {u.scheme!r})")
    if any(f in host or f in (u.path or "").lower() for f in FORBIDDEN_HOST_FRAGMENTS):
        raise UnsafeDestination(f"refusing to deliver a notification to a broker host ({host})")
    return url


@dataclass
class Message:
    kind: str                     # brief | alert | digest | recap
    title: str
    body: str                     # markdown / plain text
    urgency: str = "normal"       # urgent | normal
    link: str | None = None
    html: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        return f"{self.title}\n\n{self.body}" + (f"\n\n{self.link}" if self.link else "")


@dataclass
class DeliveryResult:
    channel: str
    ok: bool
    detail: str = ""


class Channels:
    """Fan a message out to every enabled channel. ``session`` / ``smtp_factory`` / ``environ`` are injectable for tests."""

    def __init__(self, delivery_cfg: dict[str, Any], reports_dir: Path, session: Any | None = None,
                 smtp_factory: Callable[..., Any] | None = None, environ: dict[str, str] | None = None, echo: Callable[[str], None] = print) -> None:
        self.cfg = delivery_cfg.get("channels", {})
        self.reports_dir = Path(reports_dir)
        self.session = session
        self.smtp_factory = smtp_factory
        self.env = environ if environ is not None else os.environ
        self.echo = echo

    @classmethod
    def from_config(cls, config: Any, **kw: Any) -> Channels:
        d = config.section("delivery")
        return cls(d, config.root / d.get("reports_dir", "reports"), **kw)

    def _on(self, name: str) -> bool:
        return bool((self.cfg.get(name) or {}).get("enabled"))

    def deliver(self, msg: Message) -> list[DeliveryResult]:
        out = []
        for name, fn in (("console", self._console), ("file", self._file), ("slack", self._slack), ("discord", self._discord),
                         ("webhook", self._generic), ("email", self._email)):
            if not self._on(name):
                continue
            try:
                out.append(DeliveryResult(name, True, fn(msg) or ""))
            except Exception as exc:              # one broken channel must not stop the others
                log.error("delivery failed", extra={"ctx": {"channel": name, "kind": msg.kind, "error": f"{type(exc).__name__}: {exc}"}})
                out.append(DeliveryResult(name, False, f"{type(exc).__name__}: {exc}"))
        return out

    # ------------------------------------------------------------------ channels
    def _console(self, msg: Message) -> str:
        self.echo(("🚨 " if msg.urgency == "urgent" else "") + msg.text())
        return "printed"

    def _file(self, msg: Message) -> str:
        p = self.reports_dir / "notifications.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "kind": msg.kind, "urgency": msg.urgency, "title": msg.title,
                                 "body": msg.body, "link": msg.link}) + "\n")
        return str(p)

    def _url(self, name: str, key: str = "webhook_url_env") -> str:
        var = (self.cfg.get(name) or {}).get(key) or (self.cfg.get(name) or {}).get("url_env")
        url = self.env.get(var or "", "")
        if not url:
            raise RuntimeError(f"{name}: env var {var} is not set")
        return _check_destination(url)

    def _http(self, url: str, payload: dict[str, Any]) -> str:
        import requests

        sess = self.session or requests.Session()
        r = sess.post(_check_destination(url), json=payload, timeout=10)
        code = getattr(r, "status_code", 200)
        if code >= 400:
            raise RuntimeError(f"HTTP {code}")
        return f"HTTP {code}"

    def _slack(self, msg: Message) -> str:
        return self._http(self._url("slack"), {"text": msg.text()[:39000]})

    def _discord(self, msg: Message) -> str:
        return self._http(self._url("discord"), {"content": msg.text()[:1990]})

    def _generic(self, msg: Message) -> str:
        return self._http(self._url("webhook"), {"kind": msg.kind, "urgency": msg.urgency, "title": msg.title, "body": msg.body[:20000], "link": msg.link,
                                                 "meta": msg.meta})

    def _email(self, msg: Message) -> str:
        c = self.cfg.get("email") or {}
        host, user, pw, to = (self.env.get(c.get(k, ""), "") for k in ("smtp_host_env", "smtp_user_env", "smtp_password_env", "to_env"))
        if not (host and to):
            raise RuntimeError("email: SMTP host / recipient env vars are not set")
        if any(f in host.lower() for f in FORBIDDEN_HOST_FRAGMENTS):
            raise UnsafeDestination("refusing an SMTP host on a broker domain")
        em = EmailMessage()
        em["Subject"] = ("[URGENT] " if msg.urgency == "urgent" else "") + msg.title
        em["From"] = user or "adesk"
        em["To"] = to
        em.set_content(msg.text())
        if msg.html:
            em.add_alternative(msg.html, subtype="html")
        factory = self.smtp_factory or (lambda h, p: smtplib.SMTP_SSL(h, p, context=ssl.create_default_context(), timeout=20))
        with factory(host, int(c.get("smtp_port", 465))) as s:
            if user and pw:
                s.login(user, pw)
            s.send_message(em)
        return f"emailed {to}"
