import asyncio
import base64
import importlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from core.edit_router import EditRouter
from core.gemini_edit import GeminiEditBackend
from core.image_manager import ImageManager
from core.ref_store import ReferenceStore
from core.studio_store import StudioStore
from test_background_pipeline_event import _plugin
from test_main_initialize_request_mode import _load_module


def _make_rgb_png(color=(120, 140, 160), size=(48, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_rgba_png(size=(48, 64)) -> bytes:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for y in range(12, 52):
        for x in range(10, 38):
            im.putpixel((x, y), (220, 60, 80, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_gemini_extract_images_skips_thought_previews():
    thought_img = _make_rgb_png((10, 10, 10), (16, 16))
    layer_0 = _make_rgb_png((200, 200, 200), (48, 64))
    layer_1 = _make_rgba_png((48, 64))

    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "thought": True,
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(thought_img).decode(),
                            },
                        },
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(layer_0).decode(),
                            }
                        },
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": base64.b64encode(layer_1).decode(),
                            }
                        },
                    ]
                }
            }
        ]
    }
    extracted = GeminiEditBackend._extract_images(payload)
    assert extracted == [layer_0, layer_1]

    # Falls back to thought images only if no non-thought output exists.
    only_thought = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "thought": True,
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": base64.b64encode(thought_img).decode(),
                            },
                        }
                    ]
                }
            }
        ]
    }
    assert GeminiEditBackend._extract_images(only_thought) == [thought_img]


def test_gemini_decompose_layers_preserves_all_layers_and_rgba_alpha(tmp_path):
    async def run():
        imgr = ImageManager({}, tmp_path)
        backend = GeminiEditBackend(
            imgr=imgr,
            settings={
                "api_url": "https://hajimi.165201.xyz",
                "api_keys": ["sk-test"],
                "model": "gemini-nano-banana-3",
                "resolution": "2K",
                "output_format": "jpeg",  # Must be overridden to PNG for layers!
            },
        )
        bg = _make_rgb_png((230, 220, 210), (48, 64))
        fg1 = _make_rgba_png((48, 64))
        fg2 = _make_rgba_png((48, 64))
        captured = {}

        async def fake_request(parts, **kwargs):
            captured["parts"] = parts
            captured["kwargs"] = kwargs
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "thought": True,
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(_make_rgb_png()).decode(),
                                    },
                                },
                                {
                                    "inlineData": {
                                        "mimeType": "image/jpeg",
                                        "data": base64.b64encode(bg).decode(),
                                    }
                                },
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(fg1).decode(),
                                    }
                                },
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": base64.b64encode(fg2).decode(),
                                    }
                                },
                            ]
                        }
                    }
                ]
            }

        backend._request = fake_request
        try:
            paths = await backend.decompose_layers(
                [_make_rgb_png()],
                prompt="只拆背景和人物",
                resolution="2K",
                aspect_ratio="3:4",
            )
            assert len(paths) == 3
            assert all(p.suffix == ".png" for p in paths)
            assert captured["kwargs"]["resolution"] == "2K"
            assert captured["kwargs"]["aspect_ratio"] == "3:4"
            assert "只拆背景和人物" in captured["parts"][-1]["text"]

            # Verify RGBA alpha channel is preserved losslessly on foreground layers
            with Image.open(paths[1]) as layer1:
                assert layer1.mode == "RGBA"
                assert layer1.size == (48, 64)
                assert layer1.getpixel((0, 0))[3] == 0
                assert layer1.getpixel((20, 30))[3] == 255
        finally:
            await imgr.close()

    asyncio.run(run())


def test_gemini_request_encodes_background_and_task_and_strips_max_tokens(tmp_path):
    async def run():
        imgr = ImageManager({}, tmp_path)
        backend = GeminiEditBackend(
            imgr=imgr,
            settings={
                "api_url": "https://hajimi.165201.xyz",
                "api_keys": ["sk-test"],
                "model": "gemini-nano-banana-3",
                "resolution": "4K",
                "max_output_tokens": 8192,
            },
        )
        sent_payloads = []

        class _FakeResp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def json(self):
                return {"candidates": []}

        class _FakeSession:
            closed = False

            def post(self, url, *, json=None, headers=None, proxy=None):
                sent_payloads.append(json)
                return _FakeResp()

            async def close(self):
                self.closed = True

        backend._session = _FakeSession()
        try:
            await backend._request(
                [{"text": "sticker"}],
                resolution="2K",
                aspect_ratio="1:1",
                background="transparent",
                image_task="upscale",
            )
            assert len(sent_payloads) == 1
            gc = sent_payloads[0]["generationConfig"]
            assert "maxOutputTokens" not in gc
            assert gc["imageConfig"] == {
                "imageSize": "2K",
                "aspectRatio": "1:1",
                "background": "TRANSPARENT",
                "task": "upscale",
            }
        finally:
            await imgr.close()

    asyncio.run(run())


def test_edit_router_decompose_layers_prefers_nano_banana_3(tmp_path):
    async def run():
        imgr = ImageManager({}, tmp_path)
        config = {
            "providers": [
                {
                    "id": "old_gemini",
                    "__template_key": "gemini_native",
                    "api_url": "https://example.com",
                    "api_keys": ["k1"],
                    "model": "gemini-3-pro-image",
                },
                {
                    "id": "nb3",
                    "__template_key": "gemini_native",
                    "api_url": "https://hajimi.165201.xyz",
                    "api_keys": ["k2"],
                    "model": "gemini-nano-banana-3",
                },
                {
                    "id": "openai_img",
                    "__template_key": "openai_images",
                    "base_url": "https://example.com/v1",
                    "api_keys": ["k3"],
                    "model": "gpt-image-2",
                },
            ],
            "features": {
                "edit": {
                    "enabled": True,
                    "chain": [{"provider_id": "old_gemini"}],
                }
            },
        }
        router = EditRouter(config, imgr, tmp_path)
        assert router.get_layer_decomposition_backends() == ["nb3", "old_gemini"]

        nb3_backend = router.registry.get_backend("nb3")
        out0 = tmp_path / "l0.png"
        out1 = tmp_path / "l1.png"
        out0.write_bytes(_make_rgb_png())
        out1.write_bytes(_make_rgba_png())
        nb3_backend.decompose_layers = AsyncMock(return_value=[out0, out1])

        try:
            res = await router.decompose_layers([_make_rgb_png()], prompt="拆开前景")
            assert res == [out0, out1]
            nb3_backend.decompose_layers.assert_awaited_once()
            _, kwargs = nb3_backend.decompose_layers.call_args
            assert kwargs["aspect_ratio"] == "3:4"

            with pytest.raises(RuntimeError, match="不支持拆图层"):
                await router.decompose_layers([_make_rgb_png()], backend="openai_img")
        finally:
            await router.close()
            await imgr.close()

    asyncio.run(run())


def test_studio_store_preserves_rgba_thumbnails_and_cleans_up_on_delete(tmp_path):
    store = StudioStore(tmp_path)
    rgba_bytes = _make_rgba_png((64, 64))
    asset = store.add_image(rgba_bytes, kind="history", metadata={"name": "layer_01"})
    assert asset["has_alpha"] is True

    thumb_path = store.asset_path(asset["id"], thumbnail=True)
    preview_path = store.asset_path(asset["id"], thumbnail="preview")
    assert thumb_path.suffix == ".png"
    assert preview_path.suffix == ".png"
    with Image.open(thumb_path) as thumb_img:
        assert thumb_img.mode == "RGBA"
        assert thumb_img.getpixel((0, 0))[3] == 0
        assert thumb_img.getpixel((20, 30))[3] == 255

    # Opaque images keep JPEG thumbnails for size efficiency.
    opaque_asset = store.add_image(_make_rgb_png(), kind="history")
    assert opaque_asset["has_alpha"] is False
    assert store.asset_path(opaque_asset["id"], thumbnail=True).suffix == ".jpg"

    res = store.delete_assets([asset["id"]])
    assert res["deleted"] == [asset["id"]]
    assert not thumb_path.exists()
    assert not preview_path.exists()


def test_studio_decompose_layers_durable_job_archives_all_layers(tmp_path):
    async def run():
        main, _ = _load_module()
        studio_mod = importlib.import_module(main.__package__ + ".core.studio")

        class Config(dict):
            def save_config(self):
                pass

        conf = Config(
            providers=[
                {
                    "id": "nb3",
                    "__template_key": "gemini_native",
                    "api_url": "https://hajimi.165201.xyz",
                    "api_keys": ["secret-key"],
                    "model": "gemini-nano-banana-3",
                }
            ],
            features={
                "edit": {"enabled": True, "chain": [{"provider_id": "nb3"}]}
            },
        )
        plugin = _plugin(main, None)
        plugin.data_dir = tmp_path
        plugin.refs = ReferenceStore(tmp_path)
        plugin.config = conf
        plugin.imgr = SimpleNamespace()
        plugin.context.get_all_providers = lambda: []
        plugin.context.register_web_api = lambda *args, **kwargs: None
        plugin.registry = studio_mod.ProviderRegistry(
            conf, imgr=plugin.imgr, data_dir=tmp_path
        )

        layer0_path = tmp_path / "layer0.png"
        layer1_path = tmp_path / "layer1.png"
        layer0_path.write_bytes(_make_rgb_png((200, 210, 220), (48, 64)))
        layer1_path.write_bytes(_make_rgba_png((48, 64)))

        plugin.edit = SimpleNamespace(
            decompose_layers=AsyncMock(return_value=[layer0_path, layer1_path]),
            get_layer_decomposition_backends=lambda: ["nb3"],
        )
        studio = studio_mod.Studio(plugin)
        await studio.start()
        try:
            src = studio.store.add_image(_make_rgb_png((10, 20, 30), (48, 64)))
            submitted = await studio.submit_decompose_layers(
                {
                    "asset_id": src["id"],
                    "prompt": "拆分人物与背景",
                    "provider": "nb3",
                    "request_id": "req-layer-test-1",
                }
            )
            task_id = submitted["task_id"]
            for _ in range(50):
                rec = await studio.manager.get_task(task_id)
                if rec and rec["state"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.05)

            rec = await studio.manager.get_task(task_id)
            assert rec["state"] == "completed"
            assert len(rec["items"]) == 2
            assert rec["items"][0]["has_alpha"] is False
            assert rec["items"][1]["has_alpha"] is True
            assert rec["items"][0]["asset_id"] != rec["items"][1]["asset_id"]
            assert (
                studio.store.asset_path(
                    rec["items"][1]["asset_id"], thumbnail=True
                ).suffix
                == ".png"
            )
        finally:
            await studio.close()

    asyncio.run(run())


def test_build_layers_zip_contains_all_png_layers(tmp_path):
    main, _ = _load_module()
    p0 = tmp_path / "a.png"
    p1 = tmp_path / "b.png"
    p0.write_bytes(_make_rgb_png())
    p1.write_bytes(_make_rgba_png())
    zip_path = tmp_path / "layers.zip"

    main.GiteeAIImagePlugin._build_layers_zip_sync([p0, p1], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["layer_00_background.png", "layer_01.png"]
        assert zf.read("layer_01.png") == p1.read_bytes()
