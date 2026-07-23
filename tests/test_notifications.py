import pytest

from weapon_detector.notifications import AlarmNotifier, EmailNotifier, NotificationCenter, SmsNotifier


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Ensure tests never accidentally pick up real credentials from the host env."""
    for var in (
        "SMTP_USERNAME",
        "SMTP_PASSWORD",
        "EMAIL_FROM",
        "EMAIL_TO",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER",
        "SMS_TO",
        "ALARM_WEBHOOK_URL",
        "ALARM_MQTT_TOPIC",
    ):
        monkeypatch.delenv(var, raising=False)


class TestEmailNotifier:
    def test_not_configured_without_credentials(self):
        notifier = EmailNotifier.from_env(enabled=True, to_addrs=["ops@example.com"])
        assert notifier.is_configured is False

    def test_not_configured_when_disabled_even_with_credentials(self, monkeypatch):
        monkeypatch.setenv("SMTP_USERNAME", "bot@example.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        notifier = EmailNotifier.from_env(enabled=False, to_addrs=["ops@example.com"])
        notifier.from_addr = "bot@example.com"
        assert notifier.is_configured is False

    def test_configured_with_full_credentials(self, monkeypatch):
        monkeypatch.setenv("SMTP_USERNAME", "bot@example.com")
        monkeypatch.setenv("SMTP_PASSWORD", "secret")
        notifier = EmailNotifier.from_env(enabled=True, to_addrs=["ops@example.com"])
        notifier.from_addr = "bot@example.com"
        assert notifier.is_configured is True

    def test_send_without_config_does_not_raise(self):
        notifier = EmailNotifier.from_env(enabled=True, to_addrs=[])
        notifier.send("subject", "body")  # Should no-op silently, not raise.


class TestSmsNotifier:
    def test_not_configured_without_credentials(self):
        notifier = SmsNotifier.from_env(enabled=True, to_numbers=["+15551234567"])
        assert notifier.is_configured is False

    def test_configured_with_full_credentials(self, monkeypatch):
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACxxx")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
        monkeypatch.setenv("TWILIO_FROM_NUMBER", "+15550001111")
        notifier = SmsNotifier.from_env(enabled=True, to_numbers=["+15551234567"])
        assert notifier.is_configured is True

    def test_send_without_config_does_not_raise(self):
        notifier = SmsNotifier.from_env(enabled=True, to_numbers=[])
        notifier.send("body")


class TestAlarmNotifier:
    def test_not_configured_without_target(self):
        notifier = AlarmNotifier.from_env(enabled=True)
        assert notifier.is_configured is False

    def test_configured_with_webhook_url(self):
        notifier = AlarmNotifier.from_env(enabled=True, webhook_url="https://example.com/hook")
        assert notifier.is_configured is True

    def test_trigger_without_config_does_not_raise(self):
        notifier = AlarmNotifier.from_env(enabled=True)
        notifier.trigger({"event": "test"})


class TestNotificationCenter:
    def test_status_reports_all_channels_unconfigured_by_default(self):
        center = NotificationCenter(
            email=EmailNotifier.from_env(False),
            sms=SmsNotifier.from_env(False),
            alarm=AlarmNotifier.from_env(False),
        )
        status = center.status()
        assert status == {"email": False, "sms": False, "alarm": False}

    def test_notify_and_send_test_alert_never_raise_when_unconfigured(self):
        center = NotificationCenter(
            email=EmailNotifier.from_env(True, ["ops@example.com"]),
            sms=SmsNotifier.from_env(True, ["+15551234567"]),
            alarm=AlarmNotifier.from_env(True),
        )
        center.notify("Camera 1", "Test summary")
        center.send_test_alert("Camera 1")

    def test_notify_carries_incident_type_into_the_alarm_payload(self):
        triggered = {}

        class RecordingAlarm(AlarmNotifier):
            def trigger(self, payload):
                triggered.update(payload)

        center = NotificationCenter(
            email=EmailNotifier.from_env(False),
            sms=SmsNotifier.from_env(False),
            alarm=RecordingAlarm(enabled=True, webhook_url="https://example.com/hook"),
        )
        center.notify("Lot 2", "A car has been parked illegally.", incident_type="Illegal Parking")
        assert triggered["event"] == "Illegal Parking"
        assert triggered["camera"] == "Lot 2"
