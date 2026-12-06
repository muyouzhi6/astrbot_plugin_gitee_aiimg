import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "openai_compat_async_testpkg"
CORE_PACKAGE_NAME = f"{PACKAGE_NAME}.core"
MODULE_NAME = f"{CORE_PACKAGE_NAME}.openai_compat_backend"


class _Logger:
    def debug(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None


class _DummyImageManager:
    def __init__(self, *, fail_download: bool = False):
        self.saved_bytes: list[tuple[bytes, str]] = []
        self.downloaded_urls: list[tuple[str, str]] = []
        self.saved_b64: list[tuple[str, str]] = []
        self.fail_download = fail_download

    async def save_image(self, data: bytes, *, output_format: str = "jpeg"):
        self.saved_bytes.append((data, output_format))
        return Path("/tmp/async_saved.png")

    async def download_image(self, url: str, *, output_format: str = "jpeg"):
        self.downloaded_urls.append((url, output_format))
        if self.fail_download:
            raise RuntimeError("signed url unavailable")
        return Path("/tmp/async_downloaded.png")

    async def save_base64_image(self, b64: str, *, output_format: str = "jpeg"):
        self.saved_b64.append((b64, output_format))
        return Path("/tmp/async_b64.png")


class _FakeResponse:
    def __init__(self, status_code: int, *, json_data=None, content: bytes = b"", content_type: str = "application/json", text: str = ""):
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.headers = {"content-type": content_type}
        self.text = text or ("" if json_data is None else str(json_data))

    def json(self):
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


class _FakeAsyncHttpClient:
    def __init__(self, responses: list[_FakeResponse]):
        self._responses = list(responses)
        self.requests: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url: str, headers: dict | None = None):
        self.requests.append((url, dict(headers or {})))
        if not self._responses:
            raise AssertionError(f"Unexpected GET {url}")
        return self._responses.pop(0)


class _DummyOpenAIClient:
    def __init__(self, edit_result=None, generate_result=None):
        self.edit_result = edit_result
        self.generate_result = generate_result
        self.images = types.SimpleNamespace(
            edit=self._edit,
            generate=self._generate,
        )

    async def _edit(self, **kwargs):
        return self.edit_result

    async def _generate(self, **kwargs):
        return self.generate_result


def _load_module():
    for name in [
        MODULE_NAME,
        CORE_PACKAGE_NAME,
        PACKAGE_NAME,
        "astrbot",
        "astrbot.api",
    ]:
        sys.modules.pop(name, None)

    pkg = types.ModuleType(PACKAGE_NAME)
    pkg.__path__ = [str(ROOT)]
    sys.modules[PACKAGE_NAME] = pkg

    core_pkg = types.ModuleType(CORE_PACKAGE_NAME)
    core_pkg.__path__ = [str(ROOT / "core")]
    sys.modules[CORE_PACKAGE_NAME] = core_pkg

    sys.modules["astrbot"] = types.ModuleType("astrbot")
    api_mod = types.ModuleType("astrbot.api")
    api_mod.logger = _Logger()
    sys.modules["astrbot.api"] = api_mod

    spec = importlib.util.spec_from_file_location(
        MODULE_NAME,
        ROOT / "core" / "openai_compat_backend.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class OpenAICompatAsyncTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_edit_polls_async_image_task_and_prefers_signed_url(self):
        mod = _load_module()
        imgr = _DummyImageManager()
        backend = mod.OpenAICompatBackend(
            imgr=imgr,
            base_url="https://api.ai-media.vip",
            api_keys=["sk-secret-key"],
            default_model="seedream-5.5",
            default_size="4096x4096",
            output_format="png",
        )

        # Simulate OpenAI SDK construct_type response for HTTP 202 image.task
        from openai._models import construct_type
        from openai.types.images_response import ImagesResponse

        accepted = construct_type(
            value={
                "object": "image.task",
                "id": "imgtask_abc",
                "task_id": "imgtask_abc",
                "status": "queued",
                "execution_mode": "async",
                "execution_mode_reason": "heavy_request_auto_async",
                "poll_after_ms": 1000,
                "poll_url": "/v1/images/tasks/imgtask_abc",
                "status_url": "/v1/images/tasks/imgtask_abc?view=summary",
                "result_url": "/v1/images/tasks/imgtask_abc",
                "assets": [],
            },
            type_=ImagesResponse,
        )
        backend._clients["sk-secret-key"] = _DummyOpenAIClient(edit_result=accepted)

        fake_http = _FakeAsyncHttpClient(
            [
                _FakeResponse(
                    200,
                    json_data={
                        "object": "image.task",
                        "id": "imgtask_abc",
                        "status": "running",
                        "poll_after_ms": 1000,
                        "assets": [],
                    },
                ),
                _FakeResponse(
                    200,
                    json_data={
                        "object": "image.task",
                        "id": "imgtask_abc",
                        "status": "success",
                        "assets": [
                            {
                                "url": "/v1/images/tasks/imgtask_abc/assets/001.png",
                                "url_requires_auth": True,
                                "signed_url": "https://download.ai-media.vip/public/001.png",
                            }
                        ],
                    },
                ),
            ]
        )

        async def _no_sleep(_sec):
            return None

        with (
            patch.object(backend, "_build_async_task_http_client", return_value=fake_http),
            patch.object(mod.asyncio, "sleep", side_effect=_no_sleep),
        ):
            out = await backend.edit("make background blue", [b"\x89PNG\r\n\x1a\n"])

        self.assertEqual(out, Path("/tmp/async_downloaded.png"))
        self.assertEqual(
            imgr.downloaded_urls,
            [("https://download.ai-media.vip/public/001.png", "png")],
        )
        self.assertEqual(
            fake_http.requests[0],
            (
                "https://api.ai-media.vip/v1/images/tasks/imgtask_abc?view=summary",
                {"Authorization": "Bearer sk-secret-key"},
            ),
        )
        self.assertEqual(len(fake_http.requests), 2)

    async def test_signed_url_failure_falls_back_to_authenticated_origin_asset(self):
        mod = _load_module()
        imgr = _DummyImageManager(fail_download=True)
        backend = mod.OpenAICompatBackend(
            imgr=imgr,
            base_url="https://api.ai-media.vip/v1",
            api_keys=["sk-secret-key"],
            default_model="seedream-5.5",
            output_format="png",
        )

        accepted = {
            "object": "image.task",
            "task_id": "imgtask_fallback",
            "status": "success",
            "status_url": "/v1/images/tasks/imgtask_fallback?view=summary",
            "assets": [
                {
                    "url": "/v1/images/tasks/imgtask_fallback/assets/001.png",
                    "url_requires_auth": True,
                    "signed_url": "https://download.ai-media.vip/public/signed.png",
                }
            ],
        }
        fake_http = _FakeAsyncHttpClient(
            [
                _FakeResponse(
                    200,
                    content=b"\x89PNG\r\n\x1a\nfallback-png",
                    content_type="image/png",
                )
            ]
        )

        with patch.object(backend, "_build_async_task_http_client", return_value=fake_http):
            out = await backend._save_images_response(accepted, api_key="sk-secret-key")

        self.assertEqual(out, Path("/tmp/async_saved.png"))
        self.assertEqual(imgr.saved_bytes, [(b"\x89PNG\r\n\x1a\nfallback-png", "png")])
        self.assertEqual(
            fake_http.requests[0],
            (
                "https://api.ai-media.vip/v1/images/tasks/imgtask_fallback/assets/001.png",
                {"Authorization": "Bearer sk-secret-key"},
            ),
        )

    async def test_success_without_assets_falls_back_to_result_url_data(self):
        mod = _load_module()
        imgr = _DummyImageManager()
        backend = mod.OpenAICompatBackend(
            imgr=imgr,
            base_url="https://proxy.example.com/openai/v1",
            api_keys=["sk-proxy-key"],
            default_model="seedream-5.5",
            output_format="webp_lossless",
        )

        accepted = {
            "object": "image.task",
            "task_id": "imgtask_res",
            "status": "queued",
            "status_url": "/v1/images/tasks/imgtask_res?view=summary",
            "result_url": "/v1/images/tasks/imgtask_res",
        }
        fake_http = _FakeAsyncHttpClient(
            [
                _FakeResponse(
                    200,
                    json_data={
                        "object": "image.task",
                        "task_id": "imgtask_res",
                        "status": "success",
                        "assets": [],
                    },
                ),
                _FakeResponse(
                    200,
                    json_data={
                        "created": 123456,
                        "data": [{"b64_json": "ZmFrZS1pbWFnZQ=="}],
                    },
                ),
            ]
        )

        async def _no_sleep(_sec):
            return None

        with (
            patch.object(backend, "_build_async_task_http_client", return_value=fake_http),
            patch.object(mod.asyncio, "sleep", side_effect=_no_sleep),
        ):
            out = await backend._save_images_response(accepted, api_key="sk-proxy-key")

        self.assertEqual(out, Path("/tmp/async_b64.png"))
        self.assertEqual(imgr.saved_b64, [("ZmFrZS1pbWFnZQ==", "webp_lossless")])
        self.assertEqual(
            fake_http.requests[0][0],
            "https://proxy.example.com/openai/v1/images/tasks/imgtask_res?view=summary",
        )
        self.assertEqual(
            fake_http.requests[1][0],
            "https://proxy.example.com/openai/v1/images/tasks/imgtask_res",
        )

    async def test_failed_async_task_raises_clear_error(self):
        mod = _load_module()
        imgr = _DummyImageManager()
        backend = mod.OpenAICompatBackend(
            imgr=imgr,
            base_url="https://api.ai-media.vip",
            api_keys=["sk-secret-key"],
            default_model="seedream-5.5",
        )
        accepted = {
            "object": "image.task",
            "task_id": "imgtask_fail",
            "status": "queued",
            "status_url": "/v1/images/tasks/imgtask_fail?view=summary",
        }
        fake_http = _FakeAsyncHttpClient(
            [
                _FakeResponse(
                    200,
                    json_data={
                        "object": "image.task",
                        "task_id": "imgtask_fail",
                        "status": "failed",
                        "safe_error": "content policy violation",
                    },
                )
            ]
        )

        async def _no_sleep(_sec):
            return None

        with (
            patch.object(backend, "_build_async_task_http_client", return_value=fake_http),
            patch.object(mod.asyncio, "sleep", side_effect=_no_sleep),
        ):
            with self.assertRaisesRegex(RuntimeError, "content policy violation"):
                await backend._save_images_response(accepted, api_key="sk-secret-key")

    async def test_empty_non_task_response_still_raises_no_image_data(self):
        mod = _load_module()
        imgr = _DummyImageManager()
        backend = mod.OpenAICompatBackend(
            imgr=imgr,
            base_url="https://api.ai-media.vip",
            api_keys=["sk-secret-key"],
            default_model="seedream-5.5",
        )
        with self.assertRaisesRegex(RuntimeError, "未返回图片数据"):
            await backend._save_images_response({"data": []}, api_key="sk-secret-key")


if __name__ == "__main__":
    unittest.main()
