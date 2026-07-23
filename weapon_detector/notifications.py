"""Multi-channel alerting: email, SMS, and a physical/smart alarm trigger.

Design goals
------------
* **Never block the video loop.** Every channel sends over the network on a
  background thread; a slow/unreachable SMTP server or SMS API cannot stall
  detection.
* **Never crash the app.** Each channel is wrapped independently — if Twilio
  isn't configured, or an email bounces, the other channels and the rest of
  the pipeline keep working. Failures are logged, not raised.
* **Secrets come only from the environment**, never from `config.yaml`
  (which is committed to git). See `.env.example` / the README for the full
  list. On Cursor Cloud Agents, set these under Dashboard -> Secrets.

Supported channels
-------------------
* Email  - any SMTP server (Gmail, Outlook, SES, self-hosted...).
* SMS    - Twilio (the de-facto standard SMS API).
* Alarm  - a webhook POST (smart plug / siren / Home Assistant / IFTTT /
  n8n / literally anything that accepts an HTTP callback) and/or an MQTT
  publish (common for DIY smart-home sirens and relays), in addition to the
  local speaker alarm already handled by :class:`weapon_detector.alerts.AlertManager`.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import smtplib
import threading
from dataclasses import dataclass, field
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Callable, List, Optional

import requests

logger = logging.getLogger(__name__)


def _env_list(name: str) -> List[str]:
    raw = os.environ.get(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _run_async(fn: Callable, *args, **kwargs) -> None:
    threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True).start()


# --------------------------------------------------------------------------- #
# Email
# --------------------------------------------------------------------------- #
@dataclass
class EmailNotifier:
    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    use_tls: bool = True
    from_addr: str = ""
    to_addrs: List[str] = field(default_factory=list)

    @classmethod
    def from_env(cls, enabled: bool, to_addrs: Optional[List[str]] = None) -> "EmailNotifier":
        return cls(
            enabled=enabled,
            smtp_host=os.environ.get("SMTP_HOST", "smtp.gmail.com"),
            smtp_port=int(os.environ.get("SMTP_PORT", "587")),
            use_tls=os.environ.get("SMTP_USE_TLS", "true").lower() != "false",
            from_addr=os.environ.get("EMAIL_FROM", os.environ.get("SMTP_USERNAME", "")),
            to_addrs=to_addrs or _env_list("EMAIL_TO"),
        )

    @property
    def is_configured(self) -> bool:
        return bool(
            self.enabled
            and os.environ.get("SMTP_USERNAME")
            and os.environ.get("SMTP_PASSWORD")
            and self.from_addr
            and self.to_addrs
        )

    def _build_message(self, subject: str, body: str, attachment_path: Optional[str]) -> MIMEMultipart:
        msg = MIMEMultipart()
        msg["Subject"] = subject
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)
        msg.attach(MIMEText(body, "plain"))

        if attachment_path and Path(attachment_path).exists():
            ctype, _ = mimetypes.guess_type(attachment_path)
            maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
            with open(attachment_path, "rb") as fh:
                part = MIMEApplication(fh.read(), _subtype=subtype)
            part.add_header(
                "Content-Disposition", "attachment", filename=Path(attachment_path).name
            )
            msg.attach(part)
        return msg

    def _send_sync(self, subject: str, body: str, attachment_path: Optional[str]) -> None:
        username = os.environ["SMTP_USERNAME"]
        password = os.environ["SMTP_PASSWORD"]
        msg = self._build_message(subject, body, attachment_path)

        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
            if self.use_tls:
                server.starttls()
            server.login(username, password)
            server.sendmail(self.from_addr, self.to_addrs, msg.as_string())
        logger.info("Email alert sent to %s", ", ".join(self.to_addrs))

    def send(self, subject: str, body: str, attachment_path: Optional[str] = None) -> None:
        if not self.is_configured:
            logger.debug("Email notifier not configured/enabled; skipping.")
            return

        def _worker():
            try:
                self._send_sync(subject, body, attachment_path)
            except Exception as exc:
                logger.error("Failed to send email alert: %s", exc)

        _run_async(_worker)


# --------------------------------------------------------------------------- #
# SMS (Twilio)
# --------------------------------------------------------------------------- #
@dataclass
class SmsNotifier:
    enabled: bool = False
    to_numbers: List[str] = field(default_factory=list)

    @classmethod
    def from_env(cls, enabled: bool, to_numbers: Optional[List[str]] = None) -> "SmsNotifier":
        return cls(enabled=enabled, to_numbers=to_numbers or _env_list("SMS_TO"))

    @property
    def is_configured(self) -> bool:
        return bool(
            self.enabled
            and os.environ.get("TWILIO_ACCOUNT_SID")
            and os.environ.get("TWILIO_AUTH_TOKEN")
            and os.environ.get("TWILIO_FROM_NUMBER")
            and self.to_numbers
        )

    def _send_sync(self, body: str) -> None:
        from twilio.rest import Client  # Optional dependency, only needed if SMS is enabled.

        client = Client(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"])
        from_number = os.environ["TWILIO_FROM_NUMBER"]
        for number in self.to_numbers:
            client.messages.create(to=number, from_=from_number, body=body[:1500])
        logger.info("SMS alert sent to %s", ", ".join(self.to_numbers))

    def send(self, body: str) -> None:
        if not self.is_configured:
            logger.debug("SMS notifier not configured/enabled; skipping.")
            return

        def _worker():
            try:
                self._send_sync(body)
            except ImportError:
                logger.error("SMS alert failed: `twilio` package not installed (pip install twilio).")
            except Exception as exc:
                logger.error("Failed to send SMS alert: %s", exc)

        _run_async(_worker)


# --------------------------------------------------------------------------- #
# Physical / smart alarm (webhook + optional MQTT)
# --------------------------------------------------------------------------- #
@dataclass
class AlarmNotifier:
    """Triggers an external siren/relay/smart-plug so the alert isn't just a
    sound from the server's own speakers.

    Two integration options, either or both may be configured:

    * **Webhook** — a plain HTTP POST to any URL (Home Assistant
      `/api/services/...`, IFTTT Maker Webhook, a smart-plug's local API, a
      Raspberry-Pi relay's tiny Flask server, n8n/Zapier, etc).
    * **MQTT** — publishes a JSON payload to a topic, which is how most
      DIY/ESPHome/Tasmota-based sirens and relays are triggered.
    """

    enabled: bool = False
    webhook_url: Optional[str] = None
    mqtt_topic: Optional[str] = None

    @classmethod
    def from_env(cls, enabled: bool, webhook_url: Optional[str] = None, mqtt_topic: Optional[str] = None) -> "AlarmNotifier":
        return cls(
            enabled=enabled,
            webhook_url=webhook_url or os.environ.get("ALARM_WEBHOOK_URL"),
            mqtt_topic=mqtt_topic or os.environ.get("ALARM_MQTT_TOPIC"),
        )

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.webhook_url or self.mqtt_topic)

    def _trigger_webhook(self, payload: dict) -> None:
        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=5)
            resp.raise_for_status()
            logger.info("Alarm webhook triggered (%s).", self.webhook_url)
        except Exception as exc:
            logger.error("Failed to trigger alarm webhook: %s", exc)

    def _trigger_mqtt(self, payload: dict) -> None:
        try:
            import json

            import paho.mqtt.publish as mqtt_publish  # Optional dependency.

            mqtt_publish.single(
                self.mqtt_topic,
                payload=json.dumps(payload),
                hostname=os.environ.get("MQTT_BROKER_HOST", "localhost"),
                port=int(os.environ.get("MQTT_BROKER_PORT", "1883")),
                auth=(
                    {
                        "username": os.environ["MQTT_USERNAME"],
                        "password": os.environ.get("MQTT_PASSWORD", ""),
                    }
                    if os.environ.get("MQTT_USERNAME")
                    else None
                ),
            )
            logger.info("Alarm MQTT message published to topic '%s'.", self.mqtt_topic)
        except ImportError:
            logger.error("Alarm MQTT failed: `paho-mqtt` not installed (pip install paho-mqtt).")
        except Exception as exc:
            logger.error("Failed to publish alarm MQTT message: %s", exc)

    def trigger(self, payload: dict) -> None:
        if not self.is_configured:
            logger.debug("Alarm notifier not configured/enabled; skipping.")
            return
        if self.webhook_url:
            _run_async(self._trigger_webhook, payload)
        if self.mqtt_topic:
            _run_async(self._trigger_mqtt, payload)


# --------------------------------------------------------------------------- #
# Aggregator
# --------------------------------------------------------------------------- #
class NotificationCenter:
    """Fans an alert event out to every configured channel."""

    def __init__(self, email: EmailNotifier, sms: SmsNotifier, alarm: AlarmNotifier) -> None:
        self.email = email
        self.sms = sms
        self.alarm = alarm

    @classmethod
    def from_config(cls, cfg) -> "NotificationCenter":
        return cls(
            email=EmailNotifier.from_env(cfg.enable_email_alert, cfg.email_to or None),
            sms=SmsNotifier.from_env(cfg.enable_sms_alert, cfg.sms_to or None),
            alarm=AlarmNotifier.from_env(cfg.enable_alarm_trigger, cfg.alarm_webhook_url or None, cfg.alarm_mqtt_topic or None),
        )

    def status(self) -> dict:
        return {
            "email": self.email.is_configured,
            "sms": self.sms.is_configured,
            "alarm": self.alarm.is_configured,
        }

    def notify(
        self,
        camera_name: str,
        summary: str,
        snapshot_path: Optional[str] = None,
        incident_type: str = "Weapon Detected",
    ) -> None:
        subject = f"\U0001F6A8 {incident_type} - {camera_name}"
        self.email.send(subject=subject, body=summary, attachment_path=snapshot_path)
        self.sms.send(body=f"{subject}\n{summary}")
        self.alarm.trigger(
            {"event": incident_type, "camera": camera_name, "message": summary}
        )

    def send_test_alert(self, camera_name: str = "Test Camera") -> dict:
        """Fire a harmless test notification on every configured channel.

        Used by the 'Send test alert' button in the Streamlit dashboard so
        operators can verify their email/SMS/alarm setup without needing an
        actual incident in front of a camera.
        """
        message = (
            f"This is a TEST alert from the CCTV incident detection system for '{camera_name}'. "
            "No real incident occurred. If you received this, notifications are working."
        )
        self.notify(camera_name, message, snapshot_path=None, incident_type="Test Alert")
        return self.status()
