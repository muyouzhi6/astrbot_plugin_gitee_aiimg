"""Authenticated AstrBot studio API and durable image job integration."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .background_tasks import BackgroundImageTaskManager
from .draw_service import ImageDrawService
from .edit_router import EditRouter
from .face_lock import face_lock_for_cast
from .image_reference_bridge import build_reference_labels
from .output_spec import parse_output_intent
from .provider_registry import ProviderRegistry
from .studio_capture import capture_context
from .studio_characters import (
    resolve_characters,
    validate_character,
    targeted_reference_note,
)
from .studio_store import StudioConflict, StudioStore
from .studio_workflows import StudioWorkflows, request_key
from .studio_graph import StudioGraph, NODE_TYPES
from .studio_references import StudioReferences, MAX_REFERENCE_BYTES

MASK = "******** (已保存)"
SECRET = re.compile(r"api.?key|token|password|secret|cookie|authorization", re.I)
ENDPOINTS = ("base_url", "api_url", "server_url", "full_generate_url", "full_edit_url")


def redact(value):
    if isinstance(value, dict):
        return {
            k: (MASK if SECRET.search(k) and v else redact(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def restore_secrets(value, original):
    if value == MASK:
        if original is None:
            raise ValueError("请重新填写密钥")
        return copy.deepcopy(original)
    if isinstance(value, dict):
        original = original if isinstance(original, dict) else {}
        return {k: restore_secrets(v, original.get(k)) for k, v in value.items()}
    if isinstance(value, list):
        old = original if isinstance(original, list) else []
        return [
            restore_secrets(v, old[i] if i < len(old) else None)
            for i, v in enumerate(value)
        ]
    return value


class Studio:
    def __init__(self, plugin):
        self.plugin = plugin
        self.store = StudioStore(plugin.data_dir)
        self.schema = json.loads(
            (Path(__file__).parents[1] / "_conf_schema.json").read_text(
                encoding="utf-8-sig"
            )
        )
        self.lock = asyncio.Lock()
        self.own_manager = None
        self.retired = []
        self.tasks = set()
        self.workflows = StudioWorkflows(self)
        self.graphs = StudioGraph(self)
        self.retention_task = None
        self.references = StudioReferences(self)

    async def start(self):
        self.workflows.recover()
        self.graphs.recover()
        self.plugin.imgr.studio_store = self.store
        await asyncio.to_thread(
            self.store.import_existing,
            self.plugin.data_dir,
            self.plugin._get_selfie_conf().get("reference_images", []),
        )
        await self.references.sync()
        if self.plugin.background_tasks is None and not self.plugin._get_feature(
            "background_llm_image"
        ).get("enabled", False):
            self.own_manager = BackgroundImageTaskManager(
                self.store.root / "queue", max_running=2, max_queued=16
            )
            await self.own_manager.start()
        for action in (
            "state",
            "config",
            "models",
            "library",
            "asset",
            "upload",
            "reference-upload",
            "reference-delete",
            "character",
            "appearance",
            "workspace",
            "generate",
            "decompose-layers",
            "jobs",
            "cancel",
            "download",
            "crop",
            "plan",
            "retry",
            "favorite",
            "delete-assets",
            "storage",
            "graph",
            "graph-run",
            "graph-cancel",
        ):

            async def handler(action=action):
                return await self.handle(action)

            self.plugin.context.register_web_api(
                f"/astrbot_plugin_gitee_aiimg/studio/{action}",
                handler,
                ["GET", "POST"],
                "Image studio",
            )

        async def replace_reference(asset_id):
            return await self.handle("reference-upload", reference_id=asset_id)

        self.plugin.context.register_web_api(
            "/astrbot_plugin_gitee_aiimg/studio/reference-upload/<asset_id>",
            replace_reference,
            ["POST"],
            "Replace studio reference",
        )
        self.retention_task = asyncio.create_task(self.retention_loop())

    @property
    def manager(self):
        return self.plugin.background_tasks or self.own_manager

    async def close(self):
        if self.retention_task:
            self.retention_task.cancel()
            await asyncio.gather(self.retention_task, return_exceptions=True)
        await self.graphs.close()
        await self.workflows.close()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.own_manager:
            await self.own_manager.close()
        for registry in self.retired:
            await registry.close()

    async def protected_assets(self):
        protected = set()
        for plan in self.store.documents("plan"):
            if plan["state"] == "planning":
                protected.add(plan["source_asset"])
        for run in self.store.documents("graph_run"):
            if run["state"] == "running":
                protected.update(run.get("assets", []))
                for node in run["nodes"].values():
                    protected.update(node.get("assets", []))
                for node in run["graph"]["nodes"]:
                    if node.get("asset_id"):
                        protected.add(node["asset_id"])
        if self.manager and self.manager.started:
            for job in self.store.documents("job"):
                row = await self.manager.get_task(job["task_id"])
                if row and row["state"] not in {
                    "completed",
                    "partial",
                    "failed",
                    "cancelled",
                    "interrupted",
                }:
                    protected.update(
                        row.get("studio_snapshot", {}).get("asset_ids", [])
                    )
                    protected.update(
                        i["asset_id"] for i in row.get("items", []) if i.get("asset_id")
                    )
                    if job.get("source_asset"):
                        protected.add(job["source_asset"])
        return protected

    async def retention_loop(self):
        while True:
            await asyncio.sleep(60)
            try:
                async with self.lock:
                    protected = await self.protected_assets()
                    await asyncio.to_thread(self.store.enforce_limit, protected)
            except Exception:
                from astrbot.api import logger

                logger.warning("[studio] automatic library cleanup failed")

    def revision(self):
        return hashlib.sha256(
            json.dumps(
                dict(self.plugin.config), sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

    def config_view(self):
        return {
            "revision": self.revision(),
            "providers": redact(self.plugin.config.get("providers", [])),
            "features": redact(self.plugin.config.get("features", {})),
            "templates": self.schema["providers"]["templates"],
        }

    def provider_input(self, draft):
        original = next(
            (
                p
                for p in self.plugin.config.get("providers", [])
                if p.get("id") == draft.get("id")
            ),
            {},
        )
        if MASK in json.dumps(draft, ensure_ascii=False) and any(
            draft.get(k, "") != original.get(k, "") for k in ENDPOINTS
        ):
            raise ValueError("接口地址已更改, 请重新填写密钥后获取模型或保存")
        return restore_secrets(draft, original)

    async def save_config(self, body):
        async with self.lock:
            if self.graphs.tasks or self.workflows.tasks:
                raise ValueError("工作流或镜头规划正在执行, 请结束后保存服务商")
            if self.manager and self.manager.started:
                health = await self.manager.health_snapshot()
                if health.get("active_tasks", 0):
                    raise ValueError(
                        "仍有图片任务执行或排队, 请等待结束后保存服务商配置"
                    )
            if (
                any(getattr(self.plugin, "_image_inflight", {}).values())
                or any(getattr(self.plugin, "_video_inflight", {}).values())
                or getattr(self.plugin, "_video_tasks", set())
            ):
                raise ValueError("仍有图片或视频任务执行, 请等待结束后保存")
            if body.get("revision") != self.revision():
                raise StudioConflict("配置已在另一处修改, 请刷新后重试")
            providers = body.get("providers")
            if not isinstance(providers, list) or len(providers) > 100:
                raise ValueError("服务商列表格式错误")
            merged = copy.deepcopy(dict(self.plugin.config))
            merged["providers"] = [self.provider_input(p) for p in providers]
            for p in merged["providers"]:
                if not isinstance(p.get("extra_body", {}), dict):
                    raise ValueError("额外请求体必须是 JSON 对象")
            for feature, chain in body.get("chains", {}).items():
                if feature not in {"draw", "edit", "selfie", "video"} or not isinstance(
                    chain, list
                ):
                    raise ValueError("功能链路格式错误")
                if any(
                    not isinstance(x, dict)
                    or x.get("provider_id") not in {p.get("id") for p in providers}
                    for x in chain
                ):
                    raise ValueError("链路引用了不存在的服务商")
                merged.setdefault("features", {}).setdefault(feature, {})["chain"] = (
                    chain
                )
            for feature in ("draw", "edit", "selfie", "video"):
                for entry in (
                    merged.get("features", {}).get(feature, {}).get("chain", [])
                ):
                    if entry.get("provider_id") not in {p.get("id") for p in providers}:
                        raise ValueError("服务商仍被功能链路使用, 请先移除引用")
            registry = ProviderRegistry(
                merged, imgr=self.plugin.imgr, data_dir=self.plugin.data_dir
            )
            errors = registry.validate()
            if errors:
                raise ValueError("配置未通过校验: " + "; ".join(errors[:4]))
            backups = self.store.root / "config-backups"
            backups.mkdir(exist_ok=True)
            backup = backups / f"{time.time_ns()}.json"
            backup.touch(mode=0o600)
            backup.write_text(
                json.dumps(dict(self.plugin.config), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            original = copy.deepcopy(dict(self.plugin.config))
            self.plugin.config.clear()
            self.plugin.config.update(merged)
            try:
                self.plugin.config.save_config()
            except Exception:
                self.plugin.config.clear()
                self.plugin.config.update(original)
                raise
            self.retired.append(self.plugin.registry)
            self.plugin.registry = registry
            self.plugin.draw = ImageDrawService(
                self.plugin.config,
                self.plugin.imgr,
                self.plugin.data_dir,
                registry=registry,
            )
            self.plugin.edit = EditRouter(
                self.plugin.config,
                self.plugin.imgr,
                self.plugin.data_dir,
                registry=registry,
            )
            for old in self.retired:
                await old.close()
            self.retired.clear()
            return self.config_view()

    async def models(self, body):
        provider = self.provider_input(body["provider"])
        kind = ProviderRegistry._resolve_template_key(provider)
        url = str(
            provider.get("base_url")
            or provider.get("api_url")
            or provider.get("server_url")
            or ""
        ).rstrip("/")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("请填写有效的接口地址")
        keys = provider.get("api_keys") or [
            provider.get("api_key") or provider.get("apikey")
        ]
        if not isinstance(keys, list) or not keys or not str(keys[0] or "").strip():
            raise ValueError("请先填写 API Key")
        key = str(keys[0]).strip()
        if kind == "gemini_native":
            url = re.sub(r"/v1(?:beta)?(?:/models.*)?$", "", url) + "/v1beta/models"
            headers = {"x-goog-api-key": key}
        else:
            url = re.sub(
                r"/(?:chat/completions|images/(?:generations|edits))$", "", url
            )
            url += "/models" if re.search(r"/v\d+$", url) else "/v1/models"
            headers = {"Authorization": "Bearer " + key}
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
            response = await client.get(url, headers=headers)
            if response.status_code != 200:
                raise ValueError(
                    f"获取模型失败 (HTTP {response.status_code}), 请检查地址和密钥"
                )
            if len(response.content) > 4 * 1024 * 1024:
                raise ValueError("模型列表响应过大")
            data = response.json()
        rows = data.get("models", data.get("data", []))
        result = sorted(
            {
                str(r.get("id") or r.get("name") or "").removeprefix("models/")
                for r in rows
                if isinstance(r, dict)
            }
            - {""}
        )
        if not result:
            raise ValueError("上游未返回模型列表, 可手动填写模型 ID")
        return {"models": result, "source": "live"}

    async def submit(self, body, *, portrait=None):
        request_id = request_key(body.get("request_id"))
        manager = self.manager
        if not manager or not manager.accepting:
            raise ValueError("任务系统尚未就绪, 请稍后重试")
        prior = self.store.document("job", request_id)
        if prior:
            return {"task_id": prior["task_id"]}
        body, shots = self.workflows.generation(body)
        images, portrait_note, cast = [], "", []
        portrait_sources = ()
        ids = body.get("characters", [])
        if portrait:
            selection, portrait_note, cast = portrait
            portrait_sources = selection.sources
            images.extend(selection.images)
        elif ids:
            life = await self.plugin._get_life_context_without_llm()
            selection, portrait_note, cast = await asyncio.to_thread(
                resolve_characters,
                self.store,
                ids,
                body.get("outfits", [""] * len(ids)),
                sender="",
                scope="studio",
                bot_id="",
                life_context=life,
                administrator=True,
            )
            portrait_sources = selection.sources
            images.extend(selection.images)
        asset_ids = body.get("assets", [])
        if not isinstance(asset_ids, list) or len(asset_ids) + len(images) > 8:
            raise ValueError("每次最多使用 8 张参考图")
        for asset_id in asset_ids:
            images.append(
                await asyncio.to_thread(self.store.asset_path(asset_id).read_bytes)
            )
        extra_sources = []
        if cast and asset_ids:
            roles = body.get("asset_roles") or ["background"] * len(asset_ids)
            if (
                not isinstance(roles, list)
                or len(roles) != len(asset_ids)
                or any(
                    r
                    not in {
                        "background",
                        "style",
                        "clothing",
                        "pose",
                        "subject",
                        "object",
                    }
                    for r in roles
                )
            ):
                raise ValueError("参考图用途与图片数量不匹配")
            extra_sources = [{"role": r} for r in roles]
            portrait_note += "\n" + targeted_reference_note(
                extra_sources,
                body.get("asset_targets"),
                cast,
                ids,
                len(images) - len(asset_ids),
            )
            portrait_note += "\n额外参考图按指定用途使用, 不新增人物、不覆盖人物身份. 未指定人物用途的图片只参考背景、构图或物体."
        from .image_reference_bridge import validate_inputs

        validate_inputs(images)
        reference_labels = (
            build_reference_labels(
                list(portrait_sources) + extra_sources,
                len(images),
                reference_targets=body.get("asset_targets"),
                cast=cast,
                aliases=ids,
            )
            if cast
            else []
        )
        mode = "edit" if images else "text"
        feature = "edit" if images else "draw"
        if not self.plugin._get_feature(feature).get("enabled", True):
            raise ValueError("此生成功能已关闭")
        backend = str(body.get("provider") or "") or None
        if backend and backend not in self.plugin.registry.provider_ids():
            raise ValueError("所选服务商已不存在")
        specs = []
        for i, s in enumerate(shots):
            ep = (
                s["prompt"]
                + ("\n\n" + portrait_note if portrait_note else "")
                + ("\n" + body["workflow_note"] if body.get("workflow_note") else "")
            )
            if cast:
                ep = face_lock_for_cast(ep, cast)
            specs.append(
                {
                    "item_id": f"image-{i + 1}",
                    "title": s["title"],
                    "prompt": s["prompt"],
                    "effective_prompt": ep,
                    "state": "queued",
                }
            )
        output = parse_output_intent(str(body.get("output") or ""))
        return await self.enqueue(
            body,
            request_id,
            images,
            cast,
            asset_ids,
            specs,
            backend,
            mode,
            output,
            reference_labels=reference_labels,
        )

    async def retry(self, body):
        key = request_key(body.get("request_id"))
        existing = self.store.document("job", key)
        if existing:
            return {"task_id": existing["task_id"]}
        job = next(
            (
                j
                for j in self.store.documents("job")
                if j["task_id"] == body.get("task_id")
            ),
            None,
        )
        if not job:
            raise ValueError("任务不存在")
        record = await self.manager.get_task(job["task_id"])
        if not record or record["state"] not in {"failed", "partial"}:
            raise ValueError("只能重试已结束任务中的失败镜头")
        snapshot = record.get("studio_snapshot")
        failed = [s for s in record.get("items", []) if s["state"] == "failed"]
        if not snapshot or not failed:
            raise ValueError("原始输入已不可用, 请重新选择图片")
        images = await self.manager.read_spooled_inputs(
            tuple(snapshot["paths"]), snapshot["manifest"]
        )
        specs = [
            {k: s[k] for k in ("item_id", "title", "prompt", "effective_prompt")}
            | {"state": "queued"}
            for s in failed
        ]
        original = snapshot["body"]
        return await self.enqueue(
            original,
            key,
            images,
            snapshot["cast"],
            snapshot["asset_ids"],
            specs,
            snapshot["backend"],
            record["mode"],
            parse_output_intent(original.get("output") or ""),
            reference_labels=snapshot.get("reference_labels"),
        )

    async def enqueue(
        self,
        body,
        request_id,
        images,
        cast,
        asset_ids,
        specs,
        backend,
        mode,
        output,
        *,
        reference_labels=None,
    ):
        manager = self.manager
        prompt = body["prompt"]
        task_id = manager.new_task_id("studio")
        # The manager owns reservations, cancellation, restart recovery and scheduling.
        record, created = await manager.create_task_record(
            {
                "task_id": task_id,
                "task_kind": "studio",
                "state": "queued",
                "platform_name": "studio",
                "umo": "studio",
                "scope_hash": "studio",
                "request_fingerprint": "studio:" + request_id,
                "user_prompt": prompt,
                "effective_prompt": specs[0]["effective_prompt"],
                "requested_count": len(specs),
                "items": specs,
                "mode": mode,
                "notification_state": "not_required",
                "ack_state": "confirmed",
            },
            reservation=len(specs),
        )
        task_id = record["task_id"]
        try:
            self.store.save_document(
                "job",
                {
                    "id": request_id,
                    "task_id": task_id,
                    "prompt": prompt,
                    "created": time.time(),
                    "workspace_id": body.get("workspace_id", ""),
                    "workflow": body.get("workflow", "generate"),
                    "count": len(specs),
                    "source_asset": body.get("source_asset", ""),
                    "request": {
                        k: body.get(k)
                        for k in (
                            "workflow",
                            "prompt",
                            "assets",
                            "characters",
                            "outfits",
                            "asset_roles",
                            "asset_targets",
                            "provider",
                            "output",
                            "workspace_id",
                            "source_asset",
                            "plan_id",
                        )
                    },
                },
            )
            paths, manifest = (
                await manager.spool_inputs(task_id, images) if created else ((), [])
            )
            if created:
                await manager.transition(
                    task_id,
                    "queued",
                    {
                        "studio_snapshot": {
                            "paths": list(paths),
                            "manifest": manifest,
                            "cast": cast,
                            "asset_ids": asset_ids,
                            "backend": backend,
                            "reference_labels": list(reference_labels or []),
                            "body": {
                                k: body.get(k)
                                for k in (
                                    "prompt",
                                    "output",
                                    "workflow",
                                    "source_asset",
                                    "workspace_id",
                                )
                            },
                        }
                    },
                )
        except BaseException:
            if created:
                await manager.transition(
                    task_id, "failed", {"error": "任务输入保存失败, 尚未请求模型"}
                )
            raise
        if created:
            draw, edit = self.plugin.draw, self.plugin.edit

            async def run():
                try:

                    async def one(spec):
                        token = capture_context.set(
                            {
                                "job_id": task_id,
                                "item_id": spec["item_id"],
                                "title": spec["title"],
                                "user_prompt": prompt,
                                "characters": cast,
                                "parent_assets": asset_ids,
                                "workflow": body.get("workflow", "generate"),
                                "source_asset": body.get("source_asset", ""),
                                "workspace_id": body.get("workspace_id", ""),
                            }
                        )
                        try:

                            async def call():
                                await manager.transition(task_id, "running")
                                await manager.update_item(
                                    task_id, spec["item_id"], {"state": "running"}
                                )
                                inputs = await manager.read_spooled_inputs(
                                    paths, manifest
                                )
                                if mode == "edit":
                                    return await edit.edit(
                                        spec["effective_prompt"],
                                        inputs,
                                        backend=backend,
                                        output_intent=output,
                                        require_ordered_references=len(inputs) > 1,
                                        **(
                                            {"reference_labels": list(reference_labels)}
                                            if reference_labels
                                            else {}
                                        ),
                                    )
                                return await draw.generate(
                                    spec["effective_prompt"],
                                    provider_id=backend,
                                    output_intent=output,
                                )

                            path = await asyncio.wait_for(
                                manager.run_provider(task_id, call), 7200
                            )
                            if manager.is_cancelled(task_id):
                                raise asyncio.CancelledError
                            asset_id = capture_context.get().get("asset_id")
                            if not asset_id:
                                raise ValueError(
                                    "图片已生成但归档失败, 请检查存储空间; 不要自动重新生成"
                                )
                            await manager.update_item(
                                task_id,
                                spec["item_id"],
                                {
                                    "state": "completed",
                                    "image_generated": True,
                                    "asset_id": asset_id,
                                    "result_name": Path(path).name,
                                },
                                release_if_terminal=True,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if not manager.is_cancelled(task_id):
                                await manager.update_item(
                                    task_id,
                                    spec["item_id"],
                                    {
                                        "state": "failed",
                                        "error": BackgroundImageTaskManager.sanitize_error(
                                            exc
                                        ),
                                    },
                                    release_if_terminal=True,
                                )
                        finally:
                            capture_context.reset(token)

                    await asyncio.gather(*(one(spec) for spec in specs))
                    result = await manager.get_task(task_id)
                    assets = [
                        s["asset_id"] for s in result["items"] if s.get("asset_id")
                    ]
                    await manager.transition(
                        task_id,
                        "completed"
                        if len(assets) == len(specs)
                        else "partial"
                        if assets
                        else "failed",
                        {
                            "image_generated": bool(assets),
                            "gallery_asset_id": assets[0] if assets else "",
                            "gallery_asset_ids": assets,
                        },
                    )
                except asyncio.CancelledError:
                    await manager.transition(
                        task_id,
                        "cancelled",
                        {"error": "已停止等待; 已发送的请求可能仍计费"},
                    )
                except Exception as exc:
                    await manager.transition(
                        task_id,
                        "failed",
                        {"error": BackgroundImageTaskManager.sanitize_error(exc)},
                    )

            task = manager.start_worker(task_id, run)
            if task:
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
        return {"task_id": task_id}

    async def submit_decompose_layers(self, body):
        async with self.lock:
            manager = self.manager
            if not manager or not manager.started:
                raise ValueError("任务队列尚未启动")
            request_id = request_key(body.get("request_id"))
            existing = self.store.document("job", request_id)
            if existing:
                return {"task_id": existing["task_id"]}
            asset_id = str(body.get("asset_id") or "").strip()
            if not asset_id:
                raise ValueError("请选择需要拆图层的图片")
            source_path = self.store.asset_path(asset_id)
            image_bytes = await asyncio.to_thread(source_path.read_bytes)
            from .image_reference_bridge import validate_inputs

            validate_inputs([image_bytes])
            if not self.plugin._get_feature("edit").get("enabled", True):
                raise ValueError("改图功能已关闭")
            backend = str(body.get("provider") or "").strip() or None
            if backend and backend not in self.plugin.registry.provider_ids():
                raise ValueError("所选服务商已不存在")
            prompt = str(body.get("prompt") or "").strip()
            if len(prompt) > 4000:
                raise ValueError("提示词过长")
            output = parse_output_intent(str(body.get("output") or "").strip())
            workspace_id = str(body.get("workspace_id") or "").strip()
            task_id = manager.new_task_id("studio")
            initial_items = [
                {
                    "item_id": "layer-0",
                    "title": "拆解图层",
                    "prompt": prompt or "图层拆分",
                    "state": "queued",
                }
            ]
            record, created = await manager.create_task_record(
                {
                    "task_id": task_id,
                    "task_kind": "studio",
                    "state": "queued",
                    "platform_name": "studio",
                    "umo": "studio",
                    "scope_hash": "studio",
                    "request_fingerprint": "studio:" + request_id,
                    "user_prompt": prompt or "图层拆分",
                    "effective_prompt": prompt or "图层拆分",
                    "requested_count": 1,
                    "items": initial_items,
                    "mode": "layers",
                    "notification_state": "not_required",
                    "ack_state": "confirmed",
                },
                reservation=1,
            )
            task_id = record["task_id"]
            try:
                job_doc = {
                    "id": request_id,
                    "task_id": task_id,
                    "prompt": prompt or "图层拆分",
                    "created": time.time(),
                    "workspace_id": workspace_id,
                    "workflow": "layers",
                    "count": 1,
                    "source_asset": asset_id,
                    "request": {
                        "workflow": "layers",
                        "asset_id": asset_id,
                        "prompt": prompt,
                        "provider": backend or "",
                        "output": str(body.get("output") or "").strip(),
                        "workspace_id": workspace_id,
                    },
                }
                saved_job = self.store.save_document("job", job_doc)
                paths, manifest = (
                    await manager.spool_inputs(task_id, [image_bytes])
                    if created
                    else ((), [])
                )
                if created:
                    await manager.transition(
                        task_id,
                        "queued",
                        {
                            "studio_snapshot": {
                                "paths": list(paths),
                                "manifest": manifest,
                                "cast": [],
                                "asset_ids": [asset_id],
                                "backend": backend,
                                "body": {
                                    "prompt": prompt or "图层拆分",
                                    "output": str(body.get("output") or "").strip(),
                                    "workflow": "layers",
                                    "source_asset": asset_id,
                                    "workspace_id": workspace_id,
                                },
                            }
                        },
                    )
            except BaseException:
                if created:
                    await manager.transition(
                        task_id, "failed", {"error": "任务输入保存失败, 尚未请求模型"}
                    )
                raise

            if created:
                edit = self.plugin.edit
                registry = self.plugin.registry

                async def run():
                    token = capture_context.set(
                        {
                            "job_id": task_id,
                            "skip_auto_capture": True,
                            "workflow": "layers",
                            "source_asset": asset_id,
                            "workspace_id": workspace_id,
                        }
                    )
                    try:

                        async def call():
                            await manager.transition(task_id, "running")
                            await manager.update_item(
                                task_id, "layer-0", {"state": "running"}
                            )
                            inputs = await manager.read_spooled_inputs(paths, manifest)
                            return await edit.decompose_layers(
                                inputs,
                                prompt=prompt,
                                backend=backend,
                                output_intent=output,
                            )

                        layer_paths = await asyncio.wait_for(
                            manager.run_provider(task_id, call), 7200
                        )
                        if manager.is_cancelled(task_id):
                            raise asyncio.CancelledError

                        used_provider = backend or (
                            edit.get_layer_decomposition_backends()[0]
                            if hasattr(edit, "get_layer_decomposition_backends")
                            and edit.get_layer_decomposition_backends()
                            else ""
                        )
                        model_name = ""
                        if used_provider:
                            try:
                                model_name = registry.get(used_provider).get(
                                    "model", ""
                                )
                            except Exception:
                                model_name = ""

                        layer_items = []
                        asset_ids = []
                        total = len(layer_paths)
                        for idx, lp in enumerate(layer_paths):
                            p = Path(lp)
                            blob = await asyncio.to_thread(p.read_bytes)
                            role = "background" if idx == 0 else "foreground"
                            asset = await asyncio.to_thread(
                                self.store.add_image,
                                blob,
                                kind="history",
                                metadata={
                                    "name": f"layer_{idx:02d}",
                                    "prompt": prompt or "图层拆分",
                                    "provider": used_provider,
                                    "model": model_name,
                                    "mode": "layers",
                                    "workflow": "layers",
                                    "source_asset": asset_id,
                                    "parent_assets": [asset_id],
                                    "workspace_id": workspace_id,
                                    "job_id": task_id,
                                    "layer_index": idx,
                                    "layer_count": total,
                                    "layer_role": role,
                                },
                            )
                            has_alpha = bool(asset.get("has_alpha"))
                            title = (
                                f"图层 {idx} · 背景底图"
                                if idx == 0 and not has_alpha
                                else f"图层 {idx} · 透明元素"
                                if has_alpha
                                else f"图层 {idx}"
                            )
                            asset_ids.append(asset["id"])
                            layer_items.append(
                                {
                                    "item_id": f"layer-{idx}",
                                    "title": title,
                                    "prompt": prompt or "图层拆分",
                                    "state": "completed",
                                    "image_generated": True,
                                    "asset_id": asset["id"],
                                    "result_name": p.name,
                                    "layer_index": idx,
                                    "has_alpha": has_alpha,
                                }
                            )

                        try:
                            fresh_job = self.store.document("job", request_id) or saved_job
                            fresh_job["count"] = len(asset_ids)
                            self.store.save_document("job", fresh_job)
                        except Exception:
                            pass

                        await manager.transition(
                            task_id,
                            "completed",
                            {
                                "requested_count": len(asset_ids),
                                "items": layer_items,
                                "image_generated": bool(asset_ids),
                                "gallery_asset_id": asset_ids[0] if asset_ids else "",
                                "gallery_asset_ids": asset_ids,
                            },
                        )
                    except asyncio.CancelledError:
                        await manager.transition(
                            task_id,
                            "cancelled",
                            {"error": "已停止等待; 已发送的请求可能仍计费"},
                        )
                    except Exception as exc:
                        if not manager.is_cancelled(task_id):
                            err_text = BackgroundImageTaskManager.sanitize_error(exc)
                            await manager.update_item(
                                task_id,
                                "layer-0",
                                {"state": "failed", "error": err_text},
                                release_if_terminal=True,
                            )
                            await manager.transition(
                                task_id,
                                "failed",
                                {"error": err_text},
                            )
                    finally:
                        capture_context.reset(token)

                task = manager.start_worker(task_id, run)
                if task:
                    self.tasks.add(task)
                    task.add_done_callback(self.tasks.discard)
            return {"task_id": task_id}

    async def handle(self, action, *, reference_id=None):
        from astrbot.api.web import request, json_response, file_response

        try:
            body = (
                await request.json()
                if request.method == "POST"
                and action not in {"upload", "reference-upload"}
                else dict(request.query.items())
            )
            body = body or {}
            if reference_id is not None:
                body["id"] = reference_id
            writes = {
                "upload",
                "reference-upload",
                "reference-delete",
                "character",
                "appearance",
                "workspace",
                "generate",
                "decompose-layers",
                "cancel",
                "models",
                "crop",
                "retry",
                "favorite",
                "delete-assets",
                "graph-cancel",
            }
            if action in writes and request.method != "POST":
                return json_response({"error": "请使用 POST 请求"}, status_code=405)
            if action == "state":
                result = {
                    "version": 1,
                    "characters": self.store.documents("character"),
                    "workspaces": self.store.documents("workspace"),
                    "config": self.config_view(),
                    "planners": self.workflows.providers(),
                    "plans": self.store.documents("plan")[-30:],
                    "graphs": self.store.documents("graph"),
                    "graph_runs": [
                        self.graphs.public_run(r)
                        for r in self.store.documents("graph_run")[-30:]
                    ],
                    "node_types": NODE_TYPES,
                    "storage": self.store.library_status(),
                }
            elif action == "config":
                result = (
                    await self.save_config(body)
                    if request.method == "POST"
                    else self.config_view()
                )
            elif action == "models":
                result = await self.models(body)
            elif action == "library":
                async with self.lock:
                    await self.references.sync()
                    result = self.store.list_assets(
                        kind=body.get("kind", ""), offset=body.get("offset", 0)
                    )
            elif action == "reference-upload":
                files = await request.files()
                upload = files.get("file")
                if not upload:
                    raise ValueError("请选择图片")
                blob = await upload.read(MAX_REFERENCE_BYTES + 1)
                async with self.lock:
                    result = await self.references.change(
                        [body["id"]] if body.get("id") else [], blob=blob
                    )
            elif action == "reference-delete":
                async with self.lock:
                    self.store.validate_asset_ids(body["ids"])
                    result = await self.references.change(body["ids"])
            elif action == "favorite":
                async with self.lock:
                    result = self.store.favorite(body["ids"], body["value"])
            elif action == "delete-assets":
                async with self.lock:
                    self.store.validate_asset_ids(body["ids"])
                    active = {a["id"] for a in await self.references.sync()}
                    refs = [key for key in body["ids"] if key in active]
                    others = [key for key in body["ids"] if key not in active]
                    result = (
                        await self.references.change(refs)
                        if refs
                        else {"deleted": [], "skipped": []}
                    )
                    if others:
                        removed = await asyncio.to_thread(
                            self.store.delete_assets,
                            others,
                            extra=await self.protected_assets(),
                        )
                        result["deleted"].extend(removed["deleted"])
                        result["skipped"].extend(removed["skipped"])
            elif action == "storage":
                async with self.lock:
                    if request.method == "POST":
                        limit = body.get("max_count")
                        if (
                            isinstance(limit, bool)
                            or not isinstance(limit, int)
                            or not 0 <= limit <= 100000
                        ):
                            raise ValueError("最大数量需为 0 至 100000, 0 表示不限制")
                        self.store.save_document(
                            "settings",
                            {
                                "id": "library",
                                "revision": body.get("revision", 0),
                                "max_count": limit,
                            },
                        )
                        cleanup = await asyncio.to_thread(
                            self.store.enforce_limit, await self.protected_assets()
                        )
                    else:
                        cleanup = {}
                    result = {**self.store.library_status(), **cleanup}
            elif action == "graph":
                if request.method == "POST":
                    async with self.lock:
                        if body.get("delete"):
                            if any(
                                r["state"] == "running" and r["graph_id"] == body["id"]
                                for r in self.store.documents("graph_run")
                            ):
                                raise ValueError("工作流正在运行, 请先停止")
                            result = self.store.delete_graph(
                                body["id"], body["revision"]
                            )
                        else:
                            result = self.graphs.save(body)
                else:
                    result = self.store.document("graph", body["id"])
            elif action == "graph-run":
                if request.method == "POST":
                    async with self.lock:
                        result = await self.graphs.start(body)
                else:
                    result = self.graphs.public_run(
                        self.store.document("graph_run", body["id"])
                    )
            elif action == "graph-cancel":
                result = await self.graphs.cancel(body["id"])
            elif action == "asset":
                path = self.store.asset_path(
                    body["id"],
                    thumbnail="preview"
                    if body.get("thumbnail") == "preview"
                    else body.get("thumbnail") in {"1", True},
                )
                result = {
                    "asset": self.store.public_asset(self.store.asset(body["id"])),
                    "data_url": "data:image/"
                    + ("jpeg" if path.suffix == ".jpg" else path.suffix[1:])
                    + ";base64,"
                    + base64.b64encode(await asyncio.to_thread(path.read_bytes)).decode(
                        "ascii"
                    ),
                }
            elif action == "download":
                path = self.store.asset_path(body["id"])
                return file_response(path, filename=path.name)
            elif action == "upload":
                files = await request.files()
                upload = files.get("file")
                if not upload:
                    raise ValueError("请选择图片")
                blob = await upload.read(20 * 1024 * 1024 + 1)
                result = await asyncio.to_thread(
                    self.store.add_image,
                    blob,
                    metadata={"name": str(upload.filename or "图片")[:160]},
                )
            elif action == "crop":
                from PIL import Image, ImageOps
                import io

                source = self.store.asset_path(body["id"])
                rect = body.get("rect", [])
                if len(rect) != 4 or any(
                    not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in rect
                ):
                    raise ValueError("裁剪区域无效")
                x, y, width, height = rect
                if width <= 0 or height <= 0 or x + width > 1.001 or y + height > 1.001:
                    raise ValueError("裁剪区域超出图片")

                def crop():
                    with Image.open(source) as raw:
                        image = ImageOps.exif_transpose(raw)
                        box = tuple(
                            round(v)
                            for v in (
                                x * image.width,
                                y * image.height,
                                (x + width) * image.width,
                                (y + height) * image.height,
                            )
                        )
                        output = io.BytesIO()
                        image.crop(box).save(output, "PNG")
                    return self.store.add_image(
                        output.getvalue(),
                        metadata={"name": "裁剪图片", "parent_assets": [body["id"]]},
                    )

                result = await asyncio.to_thread(crop)
            elif action == "character":
                if body.get("delete"):
                    result = self.store.delete_character(body["id"], body["revision"])
                else:
                    result = self.store.save_document(
                        "character", validate_character(self.store, body)
                    )
            elif action == "appearance":
                c = self.store.document("character", body["character_id"])
                if not c or body["look"] not in {x["name"] for x in c["looks"]}:
                    raise ValueError("形象不存在")
                c["active_look"] = body["look"]
                result = self.store.save_document("character", c)
            elif action == "workspace":
                if (
                    not str(body.get("name", "")).strip()
                    or len(body.get("layers", [])) > 100
                ):
                    raise ValueError("请输入工作区名称, 图层最多 100 个")
                for layer in body.get("layers", []):
                    self.store.asset_path(layer["asset_id"])
                    for key in ("x", "y", "width", "height", "rotation"):
                        value = layer.get(key, 0)
                        if not isinstance(value, (int, float)) or abs(value) > 100000:
                            raise ValueError("画布图层参数错误")
                        if key in {"width", "height"} and value <= 0:
                            raise ValueError("图层宽高必须大于零")
                async with self.lock:
                    result = self.store.save_document("workspace", body)
            elif action == "generate":
                async with self.lock:
                    result = await self.submit(body)
            elif action == "decompose-layers":
                result = await self.submit_decompose_layers(body)
            elif action == "plan":
                if request.method == "POST":
                    async with self.lock:
                        result = await self.workflows.start(body)
                else:
                    result = self.store.document("plan", body["id"])
            elif action == "retry":
                async with self.lock:
                    result = await self.retry(body)
            elif action == "jobs":
                result = []
                for j in sorted(
                    self.store.documents("job"),
                    key=lambda x: x["created"],
                    reverse=True,
                )[:50]:
                    row = await self.manager.get_task(j["task_id"])
                    result.append(
                        {
                            **j,
                            "state": row.get("state", "interrupted")
                            if row
                            else "expired",
                            "asset_id": row.get("gallery_asset_id", "")
                            if row and self.store.available(row.get("gallery_asset_id"))
                            else "",
                            "error": row.get("error", "") if row else "",
                            "items": [
                                {
                                    k: s[k]
                                    for k in (
                                        "item_id",
                                        "title",
                                        "prompt",
                                        "state",
                                        "asset_id",
                                        "error",
                                        "layer_index",
                                        "has_alpha",
                                    )
                                    if k in s
                                    and (k != "asset_id" or self.store.available(s[k]))
                                }
                                | {
                                    "deleted": bool(
                                        s.get("asset_id")
                                        and not self.store.available(s["asset_id"])
                                    )
                                }
                                for s in (row.get("items", []) if row else [])
                            ],
                        }
                    )
            elif action == "cancel":
                known = {j["task_id"] for j in self.store.documents("job")}
                if body.get("task_id") not in known:
                    raise ValueError("工作台任务不存在")
                result = await self.manager.cancel_task(
                    body["task_id"], "工作台取消任务", suppress_future_injection=True
                )
            response = json_response(
                {"status": "ok", "data": {"ok": True, "data": result}}
            )
            if action in {"library", "asset", "reference-upload", "reference-delete"}:
                response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, KeyError) as exc:
            return json_response(
                {
                    "status": "error",
                    "message": str(exc),
                    "ok": False,
                    "error": str(exc),
                },
                status_code=409 if isinstance(exc, StudioConflict) else 400,
            )
        except Exception as exc:
            from astrbot.api import logger

            logger.warning("[studio] %s failed: %s", action, type(exc).__name__)
            return json_response(
                {
                    "status": "error",
                    "message": "操作未完成, 请检查配置或稍后重试",
                    "ok": False,
                    "error": "操作未完成, 请检查配置或稍后重试",
                },
                status_code=500,
            )
