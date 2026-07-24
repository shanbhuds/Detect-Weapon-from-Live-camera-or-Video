import ssl

import requests

import download_weights as dw


class TestIsSslError:
    def test_detects_ssl_module_errors(self):
        assert dw._is_ssl_error(ssl.SSLError("certificate verify failed")) is True

    def test_detects_ssl_cert_verification_error(self):
        assert dw._is_ssl_error(ssl.SSLCertVerificationError("self-signed certificate in certificate chain")) is True

    def test_detects_requests_sslerror_by_message(self):
        # requests.exceptions.SSLError wraps the underlying urllib3/ssl error;
        # its type name and/or message should still be recognized.
        exc = requests.exceptions.SSLError("SSLError: [SSL: CERTIFICATE_VERIFY_FAILED] self-signed certificate")
        assert dw._is_ssl_error(exc) is True

    def test_does_not_flag_unrelated_errors(self):
        assert dw._is_ssl_error(ValueError("something else entirely")) is False
        assert dw._is_ssl_error(requests.exceptions.ConnectionError("connection refused")) is False


class TestAlreadyPresent:
    def test_missing_file_is_not_present(self, tmp_path):
        assert dw._already_present(tmp_path / "missing.bin", min_size_bytes=10, force=False) is False

    def test_small_file_is_not_present(self, tmp_path):
        path = tmp_path / "tiny.bin"
        path.write_bytes(b"x" * 5)
        assert dw._already_present(path, min_size_bytes=10, force=False) is False

    def test_large_enough_file_is_present(self, tmp_path):
        path = tmp_path / "big.bin"
        path.write_bytes(b"x" * 20)
        assert dw._already_present(path, min_size_bytes=10, force=False) is True

    def test_force_ignores_an_existing_file(self, tmp_path):
        path = tmp_path / "big.bin"
        path.write_bytes(b"x" * 20)
        assert dw._already_present(path, min_size_bytes=10, force=True) is False


class TestInsecureFlagWiring:
    def test_insecure_flag_is_forwarded_to_both_downloaders(self, tmp_path, monkeypatch):
        calls = {}

        def fake_weapon(file_id, out, force, insecure=False):
            calls["weapon_insecure"] = insecure
            return True

        def fake_object(force, insecure=False):
            calls["object_insecure"] = insecure
            return True

        monkeypatch.setattr(dw, "download_weapon_detector", fake_weapon)
        monkeypatch.setattr(dw, "download_object_detector", fake_object)

        exit_code = dw.main(["--all", "--insecure"])
        assert exit_code == 0
        assert calls == {"weapon_insecure": True, "object_insecure": True}

    def test_without_the_flag_insecure_defaults_to_false(self, monkeypatch):
        calls = {}

        def fake_weapon(file_id, out, force, insecure=False):
            calls["weapon_insecure"] = insecure
            return True

        monkeypatch.setattr(dw, "download_weapon_detector", fake_weapon)

        exit_code = dw.main([])
        assert exit_code == 0
        assert calls["weapon_insecure"] is False
