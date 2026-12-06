from __future__ import annotations

import asyncio
import inspect
import io
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

from astrbot.api import logger

from .retry_config import parse_max_retries
from openai import AsyncOpenAI
from openai.types.images_response import ImagesResponse

from .gitee_sizes import normalize_size_text, ratio_defaults_from_sizes, size_to_ratio
from .image_format import guess_image_mime_and_ext
from .output_spec import (
    OutputIntent,
    is_gpt_image_2_model,
    resolve_gpt_image_2_size,
    select_allowed_size,
)


def _looks_like_size(s: str) -> bool:
    return bool(re.fullmatch(r"\d{2,5}x\d{2,5}", (s or "").strip()))


def resolution_to_size(resolution: str) -> str | None:
    r = (resolution or "").strip().upper()
    if not r or r == "AUTO":
        return None
    if r in {"1K", "1024"}:
        return "1024x1024"
    if r in {"2K", "2048"}:
        return "2048x2048"
    if r in {"4K", "4096"}:
        return "4096x4096"
    if _looks_like_size(r.lower()):
        return r.lower()
    return None


def _bytes_to_upload_file(image_bytes: bytes, filename: str) -> io.BytesIO:
    bio = io.BytesIO(image_bytes)
    bio.name = filename
    return bio


def _is_client_closed_error(exc: Exception) -> bool:
    msg = f"{exc!r} {exc}".lower()
    if "client has been closed" in msg:
        return True
    cur: Exception | None = exc
    for _ in range(3):
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        if not isinstance(nxt, Exception):
            break
        cur = nxt
        if "client has been closed" in f"{cur!r} {cur}".lower():
            return True
    return False


async def _resolve_awaitable(value: object) -> object:
    while inspect.isawaitable(value):
        value = await value
    return value


def build_proxy_http_client(proxy_url: str):
    proxy = str(proxy_url or "").strip()
    if not proxy:
        return None
    try:
        import httpx
    except Exception:
        return None

    for kwargs in ({"proxy": proxy}, {"proxies": proxy}):
        try:
            return httpx.AsyncClient(**kwargs)
        except TypeError:
            continue
        except Exception as e:
            logger.warning("[openai_compat] failed to build proxy client: %s", e)
            return None
    return None


def normalize_openai_compat_base_url(raw: str) -> str:
    """Normalize OpenAI-compatible base_url.

    Users may paste either:
    - https://api.x.ai
    - https://api.x.ai/v1
    - https://ai.gitee.com
    - https://ai.gitee.com/v1
    - https://proxy.example.com/openai/v1

    The OpenAI client expects base_url to include /v1 (unless the path already contains /v1/).
    """
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.rstrip("/")

    lower = s.lower()
    for suffix in (
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/images/generations",
        "/images/generations",
        "/v1/images/edits",
        "/images/edits",
        "/v1/images/edit",
        "/images/edit",
        "/v1/images",
        "/images",
    ):
        if lower.endswith(suffix):
            s = s[: -len(suffix)].rstrip("/")
            break

    # If user already included /v1 in the path anywhere (e.g. /openai/v1), keep as-is.
    if re.search(r"/v1($|/)", s):
        return s

    try:
        parts = urlsplit(s)
        if parts.scheme and parts.netloc:
            path = (parts.path or "").rstrip("/") + "/v1"
            return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")
    except Exception:
        pass

    return f"{s}/v1"


def _build_collage(images: list[bytes]) -> bytes:
    """Combine multiple reference images into a single image for backends that only accept 1 input image.

    Uses Pillow if available; otherwise falls back to the first image.
    """
    if not images:
        return b""
    if len(images) == 1:
        return images[0]

    try:
        from PIL import Image as PILImage
    except Exception:
        return images[0]

    pil_images: list[PILImage.Image] = []
    for b in images:
        try:
            pil_images.append(PILImage.open(io.BytesIO(b)).convert("RGB"))
        except Exception:
            continue

    if not pil_images:
        return images[0]

    target_h = 768
    resized: list[PILImage.Image] = []
    for im in pil_images:
        w, h = im.size
        if h <= 0:
            continue
        new_w = max(1, int(w * (target_h / h)))
        resized.append(im.resize((new_w, target_h)))

    if not resized:
        return images[0]

    total_w = sum(im.size[0] for im in resized)
    canvas = PILImage.new("RGB", (total_w, target_h), color=(0, 0, 0))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.size[0]

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=90)
    return out.getvalue()


class _NonRetryableAsyncPollError(RuntimeError):
    """Terminal 4xx polling error that should not be retried."""


class OpenAICompatBackend:
    """OpenAI-compatible Images API backend (generate/edit)."""

    @staticmethod
    def _supports_multiple_images(model: str) -> bool:
        return model.startswith("gpt-image-") or model == "chatgpt-image-latest"

    @property
    def supports_ordered_references(self) -> bool:
        return self.supports_edit and self._supports_multiple_images(self.default_model)

    def __init__(
        self,
        *,
        imgr,
        base_url: str,
        api_keys: list[str],
        timeout: int = 600,
        max_retries: int = 2,
        default_model: str = "",
        default_size: str = "4096x4096",
        supports_edit: bool = True,
        extra_body: dict | None = None,
        proxy_url: str | None = None,
        allowed_sizes: list[str] | None = None,
        ratio_default_sizes: dict[str, str] | None = None,
        output_format: str = "jpeg",
    ):
        self.imgr = imgr
        self.base_url = normalize_openai_compat_base_url(base_url)
        self.api_keys = [str(k).strip() for k in (api_keys or []) if str(k).strip()]
        self.timeout = int(timeout or 600)
        self.max_retries = parse_max_retries(max_retries)
        self.default_model = str(default_model or "").strip()
        self.default_size = normalize_size_text(
            str(default_size or "4096x4096").strip()
        )
        self.supports_edit = bool(supports_edit)
        self.extra_body = extra_body or {}
        self.output_format = str(output_format or "jpeg").strip().lower()
        self.proxy_url = str(proxy_url or "").strip() or None
        self.allowed_sizes = [
            normalize_size_text(s)
            for s in (allowed_sizes or [])
            if normalize_size_text(s)
        ]
        self._ratio_defaults = (
            ratio_defaults_from_sizes(self.allowed_sizes) if self.allowed_sizes else {}
        )
        if ratio_default_sizes and self.allowed_sizes:
            for ratio, size in ratio_default_sizes.items():
                r = str(ratio or "").strip()
                s = normalize_size_text(size)
                if r and s and s in self.allowed_sizes:
                    self._ratio_defaults[r] = s

        self._key_index = 0
        self._clients: dict[str, AsyncOpenAI] = {}
        self._http_client = None
        self._images_generate_disabled_until = 0.0
        self._images_edit_disabled_until = 0.0

    @staticmethod
    def _supports_http_client_param() -> bool:
        try:
            sig = inspect.signature(AsyncOpenAI)
        except Exception:
            try:
                sig = inspect.signature(AsyncOpenAI.__init__)  # type: ignore[misc]
            except Exception:
                return False
        return "http_client" in sig.parameters

    def _get_http_client(self):
        if not self.proxy_url:
            return None
        if self._http_client is not None:
            return self._http_client
        self._http_client = build_proxy_http_client(self.proxy_url)
        return self._http_client

    @staticmethod
    def _image_support_cooldown_seconds() -> int:
        # Some third-party gateways route different backends; a 404 may be transient.
        # Use a cooldown instead of permanent disable to avoid "worked once then never again".
        return 600

    def _is_generate_temporarily_disabled(self) -> bool:
        return time.time() < self._images_generate_disabled_until

    def _is_edit_temporarily_disabled(self) -> bool:
        return time.time() < self._images_edit_disabled_until

    def _disable_generate_temporarily(self) -> None:
        self._images_generate_disabled_until = (
            time.time() + self._image_support_cooldown_seconds()
        )

    def _disable_edit_temporarily(self) -> None:
        self._images_edit_disabled_until = (
            time.time() + self._image_support_cooldown_seconds()
        )

    @staticmethod
    def _try_get_image_size(path: Path) -> tuple[int, int] | None:
        try:
            from PIL import Image as PILImage
        except Exception:
            return None
        try:
            with PILImage.open(path) as im:
                return im.size
        except Exception:
            return None

    @staticmethod
    def _is_invalid_size_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        if "size" not in msg:
            return False
        return any(
            k in msg
            for k in (
                "invalid",
                "unsupported",
                "not supported",
                "allowed",
                "must be",
                "not one of",
            )
        )

    def _resolve_size(
        self, size: str | None, resolution: str | None
    ) -> tuple[str, str, bool]:
        raw = normalize_size_text(size)
        if not raw:
            raw = normalize_size_text(resolution_to_size(resolution or ""))
        if not raw:
            raw = self.default_size

        if not self.allowed_sizes:
            return raw, raw, False

        if raw in self.allowed_sizes:
            return raw, raw, False

        requested_ratio = size_to_ratio(raw)
        fallback = ""
        if requested_ratio:
            default_ratio = size_to_ratio(self.default_size)
            if (
                self.default_size in self.allowed_sizes
                and default_ratio == requested_ratio
            ):
                fallback = self.default_size
            else:
                fallback = self._ratio_defaults.get(requested_ratio, "")

        if not fallback and self.default_size in self.allowed_sizes:
            fallback = self.default_size

        if not fallback and self.allowed_sizes:
            fallback = self.allowed_sizes[0]

        return fallback or raw, raw, True

    def resolve_output_intent(self, intent: OutputIntent) -> dict[str, str]:
        if is_gpt_image_2_model(self.default_model):
            selected = resolve_gpt_image_2_size(
                intent,
                default_size=self.default_size,
            )
            if selected:
                return {"size": selected}
        if intent.exact_size:
            return {"size": intent.exact_size}
        if self.allowed_sizes:
            selected = select_allowed_size(
                intent,
                self.allowed_sizes,
                default_size=self.default_size,
            )
            if selected:
                return {"size": selected}
        return intent.to_legacy_kwargs()

    async def close(self) -> None:
        for client in self._clients.values():
            try:
                await client.close()
            except Exception:
                pass
        self._clients.clear()
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None

    def _next_key(self) -> str:
        if not self.api_keys:
            raise RuntimeError("未配置 API Key")
        key = self.api_keys[self._key_index]
        self._key_index = (self._key_index + 1) % len(self.api_keys)
        return key

    def _get_client(self, key: str) -> AsyncOpenAI:
        client = self._clients.get(key)
        if client is None:
            kwargs: dict = {
                "base_url": self.base_url,
                "api_key": key,
                "timeout": self.timeout,
                "max_retries": self.max_retries,
            }
            if self.proxy_url and self._supports_http_client_param():
                http_client = self._get_http_client()
                if http_client is not None:
                    kwargs["http_client"] = http_client
            client = AsyncOpenAI(**kwargs)
            self._clients[key] = client
        return client

    async def _recreate_client(self, key: str) -> AsyncOpenAI:
        old = self._clients.pop(key, None)
        if old is not None:
            try:
                await old.close()
            except Exception:
                pass
        kwargs: dict = {
            "base_url": self.base_url,
            "api_key": key,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.proxy_url and self._supports_http_client_param():
            http_client = self._get_http_client()
            if http_client is not None:
                kwargs["http_client"] = http_client
        client = AsyncOpenAI(**kwargs)
        self._clients[key] = client
        return client

    def _resolve_endpoint_url(self, path_or_url: str) -> str:
        raw = str(path_or_url or "").strip()
        if not raw:
            return ""
        if raw.startswith(("http://", "https://")):
            return raw
        base_parts = urlsplit(self.base_url)
        if not (base_parts.scheme and base_parts.netloc):
            return raw
        origin = f"{base_parts.scheme}://{base_parts.netloc}"
        base_path = (base_parts.path or "").rstrip("/")
        prefix = base_path[:-3].rstrip("/") if base_path.lower().endswith("/v1") else base_path
        if raw.startswith("/"):
            if prefix and not raw.startswith(prefix + "/"):
                return f"{origin}{prefix}{raw}"
            return f"{origin}{raw}"
        return urljoin(f"{self.base_url.rstrip('/')}/", raw)

    def _is_same_origin(self, url: str) -> bool:
        a = urlsplit(self.base_url)
        b = urlsplit(url)
        return bool(
            a.scheme
            and a.netloc
            and a.scheme.lower() == b.scheme.lower()
            and a.netloc.lower() == b.netloc.lower()
        )

    def _build_async_task_http_client(self):
        import httpx

        read_timeout = max(30.0, min(float(self.timeout or 600), 120.0))
        timeout = httpx.Timeout(
            connect=15.0,
            read=read_timeout,
            write=30.0,
            pool=15.0,
        )
        base_kwargs = {"timeout": timeout, "follow_redirects": True}
        if not self.proxy_url:
            return httpx.AsyncClient(**base_kwargs)
        for proxy_key in ("proxy", "proxies"):
            try:
                return httpx.AsyncClient(**base_kwargs, **{proxy_key: self.proxy_url})
            except TypeError:
                continue
        return httpx.AsyncClient(**base_kwargs)

    @staticmethod
    async def _extract_response_dict(resp: object) -> dict | None:
        if isinstance(resp, dict):
            return resp
        for method_name in ("to_dict", "model_dump"):
            fn = getattr(resp, method_name, None)
            if callable(fn):
                try:
                    dumped = await _resolve_awaitable(fn())
                    if isinstance(dumped, dict):
                        return dumped
                except Exception:
                    pass
        extra = getattr(resp, "model_extra", None)
        if isinstance(extra, dict) and extra:
            out = dict(extra)
            for attr in ("data", "object", "id", "task_id", "status", "assets"):
                if attr not in out and hasattr(resp, attr):
                    out[attr] = getattr(resp, attr)
            return out
        return None

    @staticmethod
    def _is_async_image_task(payload: dict | None) -> bool:
        if not isinstance(payload, dict):
            return False
        obj = str(payload.get("object") or "").strip().lower()
        if obj == "image.task":
            return True
        exec_mode = str(payload.get("execution_mode") or "").strip().lower()
        has_task_id = bool(
            str(payload.get("task_id") or payload.get("id") or "").strip()
        )
        has_poll_link = any(
            str(payload.get(k) or "").strip()
            for k in ("status_url", "poll_url", "result_url")
        )
        if exec_mode == "async" and (has_task_id or has_poll_link):
            return True
        status = str(
            payload.get("status") or payload.get("task_status") or ""
        ).strip().lower()
        return has_poll_link and has_task_id and bool(status)

    @staticmethod
    def _extract_task_error(payload: dict) -> str:
        for key in ("safe_error", "error", "message", "error_code"):
            val = payload.get(key)
            if isinstance(val, dict):
                detail = val.get("message") or val.get("error") or val.get("code")
                if detail:
                    return str(detail).strip()
            elif val:
                return str(val).strip()
        return "unknown error"

    async def _save_data_items(self, data: object) -> Path:
        if isinstance(data, list):
            items = data
        else:
            try:
                items = list(data)
            except TypeError:
                items = [data]

        if not items:
            raise RuntimeError("未返回图片数据")

        img = await _resolve_awaitable(items[0])
        if isinstance(img, dict):
            url = await _resolve_awaitable(img.get("url"))
            b64_json = await _resolve_awaitable(img.get("b64_json"))
        else:
            url = await _resolve_awaitable(getattr(img, "url", None))
            b64_json = await _resolve_awaitable(getattr(img, "b64_json", None))

        if url:
            return await self.imgr.download_image(
                str(url), output_format=self.output_format
            )
        if b64_json:
            return await self.imgr.save_base64_image(
                str(b64_json), output_format=self.output_format
            )
        raise RuntimeError("返回数据不包含图片")

    async def _save_async_assets(
        self,
        assets: list,
        *,
        api_key: str | None,
        http_client,
    ) -> Path:
        last_exc: Exception | None = None
        for asset in assets:
            if not isinstance(asset, dict):
                continue

            b64_val = asset.get("b64_json") or asset.get("base64")
            if b64_val:
                return await self.imgr.save_base64_image(
                    str(b64_val), output_format=self.output_format
                )

            candidates: list[tuple[str, bool]] = []
            seen_urls: set[str] = set()

            def _add_candidate(raw_url: object, prefer_auth: bool) -> None:
                resolved = self._resolve_endpoint_url(str(raw_url or ""))
                if not resolved or resolved in seen_urls:
                    return
                seen_urls.add(resolved)
                use_auth = bool(
                    prefer_auth and api_key and self._is_same_origin(resolved)
                )
                candidates.append((resolved, use_auth))

            if asset.get("signed_url"):
                _add_candidate(asset.get("signed_url"), False)
            raw_url = str(asset.get("url") or "").strip()
            if raw_url and (asset.get("url_requires_auth") or raw_url.startswith("/")):
                _add_candidate(raw_url, True)
            if asset.get("download_url"):
                _add_candidate(asset.get("download_url"), True)
            if raw_url:
                _add_candidate(raw_url, bool(asset.get("url_requires_auth")))

            for target_url, use_auth in candidates:
                try:
                    if use_auth:
                        resp = await http_client.get(
                            target_url,
                            headers={"Authorization": f"Bearer {api_key}"},
                        )
                        if resp.status_code >= 400:
                            raise RuntimeError(
                                f"HTTP {resp.status_code}: {resp.text[:200]}"
                            )
                        content = resp.content
                        ct = str(resp.headers.get("content-type") or "").lower()
                        if not content or any(
                            bad in ct for bad in ("text/html", "application/json", "text/plain")
                        ):
                            raise RuntimeError(
                                f"unexpected asset response (content-type={ct or 'unknown'}, bytes={len(content)})"
                            )
                        return await self.imgr.save_image(
                            content, output_format=self.output_format
                        )
                    return await self.imgr.download_image(
                        target_url, output_format=self.output_format
                    )
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "[OpenAICompat][async_task] 下载结果图失败，尝试下一候选: %s",
                        exc,
                    )

        if last_exc is not None:
            raise RuntimeError(f"异步图片任务结果下载失败: {last_exc}") from last_exc
        raise RuntimeError("异步图片任务成功但未返回可用图片资源")

    async def _poll_and_save_async_task(
        self,
        initial_payload: dict,
        *,
        api_key: str | None,
    ) -> Path:
        task_id = str(
            initial_payload.get("task_id") or initial_payload.get("id") or ""
        ).strip()
        poll_raw = (
            initial_payload.get("status_url")
            or initial_payload.get("poll_url")
            or initial_payload.get("result_url")
            or (f"/v1/images/tasks/{task_id}" if task_id else "")
        )
        result_raw = (
            initial_payload.get("result_url")
            or initial_payload.get("poll_url")
            or (f"/v1/images/tasks/{task_id}" if task_id else "")
        )
        poll_url = self._resolve_endpoint_url(str(poll_raw or ""))
        result_url = self._resolve_endpoint_url(str(result_raw or ""))
        if not poll_url:
            raise RuntimeError("异步图片任务缺少轮询地址")

        headers: dict[str, str] = {}
        if api_key and self._is_same_origin(poll_url):
            headers["Authorization"] = f"Bearer {api_key}"

        success_statuses = {
            "success",
            "succeeded",
            "succeed",
            "completed",
            "done",
            "partial_success",
        }
        failure_statuses = {
            "failed",
            "fail",
            "error",
            "cancelled",
            "canceled",
            "expired",
            "rejected",
            "timeout",
        }

        poll_timeout = max(30, int(self.timeout or 600))
        deadline = time.monotonic() + poll_timeout
        started = time.monotonic()
        state: dict = initial_payload
        consecutive_errors = 0

        logger.info(
            "[OpenAICompat][async_task] 服务端切入异步任务，开始轮询: task_id=%s status=%s reason=%s",
            task_id or "unknown",
            state.get("status") or state.get("task_status") or "",
            state.get("execution_mode_reason") or "",
        )

        async with self._build_async_task_http_client() as http_client:
            while True:
                if state.get("data"):
                    return await self._save_data_items(state["data"])

                status = str(
                    state.get("status") or state.get("task_status") or ""
                ).strip().lower()
                assets = state.get("assets")

                if status in failure_statuses:
                    detail = self._extract_task_error(state)
                    raise RuntimeError(
                        f"异步图片任务失败 ({task_id or 'unknown'}): {detail}"
                    )

                if status in success_statuses:
                    if isinstance(assets, list) and assets:
                        logger.info(
                            "[OpenAICompat][async_task] 任务完成: task_id=%s assets=%s elapsed=%.2fs",
                            task_id or "unknown",
                            len(assets),
                            time.monotonic() - started,
                        )
                        return await self._save_async_assets(
                            assets, api_key=api_key, http_client=http_client
                        )
                    if result_url and result_url != poll_url:
                        res_headers = (
                            {"Authorization": f"Bearer {api_key}"}
                            if api_key and self._is_same_origin(result_url)
                            else {}
                        )
                        res = await http_client.get(result_url, headers=res_headers)
                        if res.status_code >= 400:
                            raise RuntimeError(
                                f"获取异步图片结果失败 HTTP {res.status_code}: {res.text[:300]}"
                            )
                        result_payload = res.json()
                        if isinstance(result_payload, dict):
                            if result_payload.get("data"):
                                return await self._save_data_items(
                                    result_payload["data"]
                                )
                            res_assets = result_payload.get("assets")
                            if isinstance(res_assets, list) and res_assets:
                                return await self._save_async_assets(
                                    res_assets,
                                    api_key=api_key,
                                    http_client=http_client,
                                )
                    raise RuntimeError(
                        f"异步图片任务完成但未返回图片数据 ({task_id or 'unknown'})"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"异步图片任务轮询超时: task_id={task_id or 'unknown'}, timeout={poll_timeout}s"
                    )

                try:
                    raw_ms = float(state.get("poll_after_ms") or 2000)
                except (TypeError, ValueError):
                    raw_ms = 2000.0
                sleep_s = min(max(raw_ms / 1000.0, 1.0), 5.0, remaining)
                await asyncio.sleep(sleep_s)

                try:
                    poll_resp = await http_client.get(poll_url, headers=headers)
                    if poll_resp.status_code in {408, 429, 500, 502, 503, 504}:
                        raise RuntimeError(
                            f"HTTP {poll_resp.status_code}: {poll_resp.text[:200]}"
                        )
                    if poll_resp.status_code >= 400:
                        raise _NonRetryableAsyncPollError(
                            f"异步图片任务轮询失败 HTTP {poll_resp.status_code}: {poll_resp.text[:300]}"
                        )
                    parsed = poll_resp.json()
                    if not isinstance(parsed, dict):
                        raise RuntimeError(f"轮询返回非对象 JSON: {type(parsed).__name__}")
                    state = parsed
                    consecutive_errors = 0
                except _NonRetryableAsyncPollError:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    logger.warning(
                        "[OpenAICompat][async_task] 轮询异常 (%s/5) task_id=%s: %s",
                        consecutive_errors,
                        task_id or "unknown",
                        exc,
                    )
                    if consecutive_errors >= 5 or time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"异步图片任务轮询失败 ({task_id or 'unknown'}): {exc}"
                        ) from exc
                    await asyncio.sleep(min(2.0 * consecutive_errors, 5.0))

    async def _save_images_response(
        self,
        resp: ImagesResponse,
        *,
        api_key: str | None = None,
    ) -> Path:
        resp = await _resolve_awaitable(resp)

        if isinstance(resp, dict):
            data = await _resolve_awaitable(resp.get("data"))
        else:
            data = await _resolve_awaitable(getattr(resp, "data", None))

        dumped: dict | None = None
        if data is None:
            dumped = await self._extract_response_dict(resp)
            if isinstance(dumped, dict):
                data = dumped.get("data")

        if data:
            return await self._save_data_items(data)

        if dumped is None:
            dumped = await self._extract_response_dict(resp)

        if self._is_async_image_task(dumped):
            return await self._poll_and_save_async_task(
                dumped,  # type: ignore[arg-type]
                api_key=api_key,
            )

        raise RuntimeError("未返回图片数据")

    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        size: str | None = None,
        resolution: str | None = None,
        extra_body: dict | None = None,
    ) -> Path:
        key = self._next_key()
        client = self._get_client(key)

        final_model = str(model or self.default_model or "").strip()
        if not final_model:
            raise RuntimeError("未配置 model")

        final_size, raw_size, fallback_used = self._resolve_size(size, resolution)
        if fallback_used:
            logger.warning(
                "[OpenAICompat][generate] 不支持的 size='%s'，已兜底为 '%s'",
                raw_size,
                final_size,
            )

        kwargs: dict = {
            "model": final_model,
            "prompt": prompt,
            "size": final_size,
        }
        eb = {}
        eb.update(self.extra_body)
        eb.update(extra_body or {})
        if eb:
            kwargs["extra_body"] = eb

        t0 = time.time()
        try:
            if self._is_generate_temporarily_disabled():
                raise RuntimeError(
                    "该后端 images.generate 暂时不可用（此前返回 404，已进入冷却期）"
                )
            resp: ImagesResponse = await client.images.generate(**kwargs)
        except Exception as e:
            if _is_client_closed_error(e):
                logger.warning(
                    "[OpenAICompat][generate] client 已关闭，重建 client 后重试一次"
                )
                client = await self._recreate_client(key)
                resp = await client.images.generate(**kwargs)
            elif (
                final_size == "4096x4096"
                and not self._supports_multiple_images(final_model)
                and self._is_invalid_size_error(e)
            ):
                logger.warning(
                    f"[OpenAICompat][generate] 4096x4096 可能不受该后端支持，尝试降级到 2048x2048: {e}"
                )
                kwargs["size"] = "2048x2048"
                resp = await client.images.generate(**kwargs)
            else:
                if "404" in str(e):
                    self._disable_generate_temporarily()
                    logger.error(
                        "[OpenAICompat][generate] 404 通常表示 base_url 填错或该服务不支持 Images API；"
                        "请确认 base_url 指向包含 /v1/images 的 OpenAI 兼容入口。"
                    )
                logger.error(
                    f"[OpenAICompat][generate] API 调用失败，base_url={self.base_url}，耗时: {time.time() - t0:.2f}s: {e}"
                )
                raise

        logger.info(f"[OpenAICompat][generate] API 响应耗时: {time.time() - t0:.2f}s")
        out_path = await self._save_images_response(resp, api_key=key)
        self._images_generate_disabled_until = 0.0
        if _looks_like_size(final_size):
            got = self._try_get_image_size(out_path)
            if got is not None and f"{got[0]}x{got[1]}" != final_size:
                logger.warning(
                    "[OpenAICompat][generate] 输出尺寸与请求不一致: requested=%s got=%sx%s (服务商可能忽略 size)",
                    final_size,
                    got[0],
                    got[1],
                )
        return out_path

    async def edit(
        self,
        prompt: str,
        images: list[bytes],
        *,
        model: str | None = None,
        size: str | None = None,
        resolution: str | None = None,
        extra_body: dict | None = None,
    ) -> Path:
        if not self.supports_edit:
            raise RuntimeError("该后端不支持改图/图生图")

        if not images:
            raise ValueError("至少需要一张图片")

        key = self._next_key()
        client = self._get_client(key)

        final_model = str(model or self.default_model or "").strip()
        if not final_model:
            raise RuntimeError("未配置 model")

        final_size, raw_size, fallback_used = self._resolve_size(size, resolution)
        if fallback_used:
            logger.warning(
                "[OpenAICompat][edit] 不支持的 size='%s'，已兜底为 '%s'",
                raw_size,
                final_size,
            )

        if self._supports_multiple_images(final_model) and len(images) > 1:
            upload = []
            for index, image_bytes in enumerate(images, start=1):
                _, ext = guess_image_mime_and_ext(image_bytes)
                upload.append(
                    _bytes_to_upload_file(image_bytes, f"reference_{index}.{ext}")
                )
        else:
            # Legacy Images-compatible models may accept only one image.
            packed = _build_collage(images) if len(images) > 1 else images[0]
            _, ext = guess_image_mime_and_ext(packed)
            upload = _bytes_to_upload_file(packed, f"input.{ext}")

        kwargs: dict = {
            "model": final_model,
            "prompt": prompt,
            "image": upload,
            "size": final_size,
        }
        eb = {}
        eb.update(self.extra_body)
        eb.update(extra_body or {})
        if eb:
            kwargs["extra_body"] = eb

        t0 = time.time()
        try:
            if self._is_edit_temporarily_disabled():
                raise RuntimeError(
                    "该后端 images.edit 暂时不可用（此前返回 404，已进入冷却期）"
                )
            resp: ImagesResponse = await client.images.edit(**kwargs)
        except Exception as e:
            if _is_client_closed_error(e):
                logger.warning(
                    "[OpenAICompat][edit] client 已关闭，重建 client 后重试一次"
                )
                client = await self._recreate_client(key)
                resp = await client.images.edit(**kwargs)
            elif (
                final_size == "4096x4096"
                and not self._supports_multiple_images(final_model)
                and self._is_invalid_size_error(e)
            ):
                logger.warning(
                    f"[OpenAICompat][edit] 4096x4096 可能不受该后端支持，尝试降级到 2048x2048: {e}"
                )
                kwargs["size"] = "2048x2048"
                resp = await client.images.edit(**kwargs)
            else:
                if "404" in str(e):
                    self._disable_edit_temporarily()
                    logger.error(
                        "[OpenAICompat][edit] 404 通常表示 base_url 填错或该服务不支持 images.edit；"
                        "请确认 base_url 指向包含 /v1/images 的 OpenAI 兼容入口，并且该服务支持改图。"
                    )
                logger.error(
                    f"[OpenAICompat][edit] API 调用失败，base_url={self.base_url}，耗时: {time.time() - t0:.2f}s: {e}"
                )
                raise

        logger.info(f"[OpenAICompat][edit] API 响应耗时: {time.time() - t0:.2f}s")
        out_path = await self._save_images_response(resp, api_key=key)
        self._images_edit_disabled_until = 0.0
        if _looks_like_size(final_size):
            got = self._try_get_image_size(out_path)
            if got is not None and f"{got[0]}x{got[1]}" != final_size:
                logger.warning(
                    "[OpenAICompat][edit] 输出尺寸与请求不一致: requested=%s got=%sx%s (服务商可能忽略 size)",
                    final_size,
                    got[0],
                    got[1],
                )
        return out_path
