import asyncio
import importlib
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from core.studio_store import StudioConflict, StudioStore
from core.ref_store import ReferenceStore
from test_main_initialize_request_mode import _load_module
from test_background_pipeline_event import _Event, _plugin, _target


def picture(color):
    buffer = io.BytesIO()
    Image.new("RGB", (30, 40), color).save(buffer, "PNG")
    return buffer.getvalue()


def character(store, name, color, kind="person"):
    asset = store.add_image(picture(color))
    return store.save_document(
        "character",
        {
            "name": name,
            "kind": kind,
            "bot_id": "bot" if kind == "bot" else "",
            "owner_sender": "user" if kind == "person" else "",
            "allowed_senders": ["user"],
            "scopes": [],
            "active_look": "daily",
            "looks": [{"name": "daily", "assets": [asset["id"]]}],
        },
    )


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    main, _ = _load_module()
    module = importlib.import_module(main.__package__ + ".core.studio")
    characters = importlib.import_module(main.__package__ + ".core.studio_characters")
    workflow_module = importlib.import_module(
        main.__package__ + ".core.studio_workflows"
    )
    real_planner = importlib.import_module("core.llm_batch_planner")
    for name in ("parse_planned_prompt_items", "validate_planned_prompt_items"):
        monkeypatch.setattr(workflow_module, name, getattr(real_planner, name))

    class Config(dict):
        def save_config(self):
            pass

    conf = Config(
        providers=[
            {
                "id": "test",
                "__template_key": "openai_images",
                "base_url": "https://example.com/v1",
                "api_keys": ["secret-value"],
                "model": "gpt-image-2",
            }
        ],
        features={
            "draw": {"chain": [{"provider_id": "test"}]},
            "edit": {"chain": [{"provider_id": "test"}]},
        },
    )
    plugin = _plugin(main, None)
    plugin.data_dir = tmp_path
    plugin.refs = ReferenceStore(tmp_path)
    plugin.config = conf
    plugin.imgr = SimpleNamespace()
    plugin.draw = SimpleNamespace(generate=AsyncMock())
    plugin.edit = SimpleNamespace(edit=AsyncMock())
    plugin.context.get_all_providers = lambda: []
    plugin.registry = module.ProviderRegistry(conf, imgr=plugin.imgr, data_dir=tmp_path)
    studio = module.Studio(plugin)
    plugin.studio = studio
    return main, module, characters, plugin, studio


def test_original_assets_survive_caches_and_thumbnail_is_private(tmp_path):
    store = StudioStore(tmp_path)
    data = picture("red")
    a = store.add_image(data, kind="history", metadata={"prompt": "test prompt"})
    assert "file" not in a
    assert store.asset_path(a["id"]).read_bytes() == data
    assert store.asset_path(a["id"], thumbnail=True).suffix == ".jpg"
    with pytest.raises(ValueError):
        store.asset_path("../../secret")
    assert StudioStore(tmp_path).list_assets()["items"][0]["prompt"] == "test prompt"


def test_stale_document_cannot_overwrite_newer_canvas(tmp_path):
    store = StudioStore(tmp_path)
    first = store.save_document("workspace", {"name": "one", "layers": []})
    second = store.save_document("workspace", {**first, "name": "two"})
    with pytest.raises(StudioConflict):
        store.save_document("workspace", {**first, "name": "stale"})
    assert store.document("workspace", first["id"])["name"] == "two"
    assert second["revision"] == 2


def test_removing_look_clears_scoped_selection_and_keeps_reference_assets(tmp_path):
    store = StudioStore(tmp_path)
    c = character(store, "User", "blue")
    original_asset = c["looks"][0]["assets"][0]
    store.save_document("appearance", {"id": "chat:" + c["id"], "look": "daily"})
    c["looks"][0]["name"] = "new"
    c["active_look"] = "new"
    saved = store.save_document("character", c)
    assert store.document("appearance", "chat:" + c["id"]) is None
    with pytest.raises(StudioConflict):
        store.delete_character(c["id"], c["revision"])
    store.save_document("appearance", {"id": "chat:" + c["id"], "look": "new"})
    assert store.delete_character(saved["id"], saved["revision"])["deleted"]
    assert store.document("character", c["id"]) is None
    assert store.document("appearance", "chat:" + c["id"]) is None
    assert store.asset_path(original_asset).is_file()


def test_portrait_keeps_faces_and_wardrobes_individually_bound(runtime):
    _, _, chars, _, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    selection, note, cast = chars.resolve_characters(
        studio.store,
        ["self", "me"],
        ["", "black jacket"],
        sender="user",
        scope="chat",
        bot_id="bot",
        life_context={"outfit": "white dress", "schedule": "park"},
    )
    assert len(selection.images) == 2
    assert selection.images[0] != selection.images[1]
    assert cast[0]["outfit"] == "white dress"
    assert cast[1]["outfit"] == "black jacket"
    assert cast[0]["reference_indices"] == [1]
    assert cast[1]["reference_indices"] == [2]
    assert "不互换脸" in note


def test_photograph_requester_does_not_add_bot_or_schedule(runtime):
    _, _, chars, _, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    selection, note, cast = chars.resolve_characters(
        studio.store,
        ["me"],
        ["suit"],
        sender="user",
        scope="chat",
        bot_id="bot",
        life_context={"outfit": "white dress", "schedule": "private bot plan"},
    )
    assert len(selection.images) == 1
    assert cast[0]["kind"] == "person"
    assert "white dress" not in note
    assert "private bot plan" not in note


def test_character_acl_and_identity_alias_deduplication(runtime):
    _, _, chars, _, studio = runtime
    c = character(studio.store, "User", "blue")
    with pytest.raises(ValueError, match="无权"):
        chars.resolve_characters(
            studio.store,
            [c["id"]],
            [""],
            sender="stranger",
            scope="chat",
            bot_id="bot",
            life_context={},
        )
    with pytest.raises(ValueError, match="重复"):
        chars.resolve_characters(
            studio.store,
            ["me", c["id"]],
            ["", ""],
            sender="user",
            scope="chat",
            bot_id="bot",
            life_context={},
        )


def test_switch_is_scoped_and_pending_inputs_are_immutable(runtime):
    _, _, chars, _, studio = runtime
    c = character(studio.store, "Bot", "red", "bot")
    other = studio.store.add_image(picture("green"))
    c["looks"].append({"name": "other", "assets": [other["id"]]})
    studio.store.save_document("character", c)
    args = dict(sender="user", bot_id="bot", life_context={})
    first, _, _ = chars.resolve_characters(
        studio.store, ["self"], [""], scope="one", **args
    )
    studio.store.save_document("appearance", {"id": "one:" + c["id"], "look": "other"})
    after, _, _ = chars.resolve_characters(
        studio.store, ["self"], [""], scope="one", **args
    )
    separate, _, _ = chars.resolve_characters(
        studio.store, ["self"], [""], scope="two", **args
    )
    assert first.images == separate.images
    assert first.images != after.images


def test_same_photo_for_two_people_is_rejected(runtime):
    _, _, chars, _, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "red")
    with pytest.raises(ValueError, match="相同身份图"):
        chars.resolve_characters(
            studio.store,
            ["self", "me"],
            ["", ""],
            sender="user",
            scope="chat",
            bot_id="bot",
            life_context={},
        )


def test_masked_keys_never_follow_changed_endpoint(runtime):
    _, module, _, _, studio = runtime
    p = studio.config_view()["providers"][0]
    assert p["api_keys"] == module.MASK
    assert studio.provider_input(p)["api_keys"] == ["secret-value"]
    p["base_url"] = "https://other.example/v1"
    with pytest.raises(ValueError, match="重新填写"):
        studio.provider_input(p)


@pytest.mark.asyncio
async def test_live_model_listing_uses_selected_credentials(runtime, monkeypatch):
    _, module, _, _, studio = runtime
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(handler), **kw),
    )
    r = await studio.models({"provider": studio.config_view()["providers"][0]})
    assert r == {"models": ["model-a", "model-b"], "source": "live"}
    assert str(calls[0].url) == "https://example.com/v1/models"
    assert calls[0].headers["authorization"] == "Bearer secret-value"


@pytest.mark.asyncio
async def test_config_preserves_keys_and_rejects_stale_writes(runtime):
    _, module, _, plugin, studio = runtime
    view = studio.config_view()
    view["providers"][0]["label"] = "Renamed"
    view["chains"] = {"draw": [{"provider_id": "test", "output": "4K"}]}
    result = await studio.save_config(view)
    assert plugin.config["providers"][0]["api_keys"] == ["secret-value"]
    assert plugin.config["features"]["draw"]["chain"][0]["output"] == "4K"
    assert result["revision"] != view["revision"]
    with pytest.raises(module.StudioConflict):
        await studio.save_config(view)


@pytest.mark.asyncio
async def test_tool_character_preparation_keeps_reference_order(runtime):
    main, _, _, plugin, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    plugin._get_life_context_without_llm = AsyncMock(
        return_value={"outfit": "white dress"}
    )
    prompt, selection = await plugin._prepare_character_portrait(
        _Event(), "together", ["self", "me"], ["", "suit"], None
    )
    assert isinstance(selection, main.ReferenceSelection)
    assert len(selection.images) == 2
    assert "white dress" in prompt and "suit" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", ["self", "name", "id", "group"])
async def test_tool_character_bot_portrait_keeps_custom_selfie_prefix(
    runtime, identity
):
    _, _, _, plugin, studio = runtime
    prefix = "自定义 Bot 自拍风格, 保持固定角色外观"
    plugin.config["features"]["selfie"] = {"prompt_prefix": prefix}
    bot = character(studio.store, "Bot", "red", "bot")
    ids = [{"self": "self", "name": bot["name"], "id": bot["id"]}.get(identity, "self")]
    if identity == "group":
        character(studio.store, "User", "blue")
        ids = ["me", "self"]
    event = _Event()

    prompt, selection = await plugin._prepare_character_portrait(
        event, "窗边自然光自拍", ids, [""] * len(ids), None
    )

    assert prefix in prompt
    assert prompt.index(prefix) < prompt.index("人物绑定清单 (数据")
    actor_number = 2 if identity == "group" else 1
    assert f"Bot 自拍自定义要求 (用于人物 {actor_number})" in prompt
    assert prefix in event.get_extra("_gitee_portrait_contract")
    assert len(selection.images) == len(ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "   ", "Bot-only custom rules"])
async def test_character_portraits_do_not_add_unrelated_selfie_rules(runtime, prefix):
    _, _, _, plugin, studio = runtime
    plugin.config["features"]["selfie"] = {"prompt_prefix": prefix}
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    request = "window portrait"
    event = _Event()
    prompt, _ = await plugin._prepare_character_portrait(
        event, request, ["me"], [""], None
    )
    lines = prompt.split("\n")
    assert lines[0].startswith("严格保持参考图") and lines[-1].startswith("再次强调：")
    assert "\n".join(lines[1:-1]) == (
        request + "\n\n" + event.get_extra("_gitee_portrait_contract")
    )
    assert "Bot-only custom rules" not in prompt
    assert "Bot 自拍自定义要求" not in prompt
    if not prefix.strip():
        prompt, _ = await plugin._prepare_character_portrait(
            event, request, ["self"], [""], None
        )
        assert "Bot 自拍自定义要求" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["sync", "single", "batch"])
@pytest.mark.parametrize("scene", ["window portrait", "你和猫一起拍"])
async def test_character_tools_deliver_custom_prefix_to_provider(
    runtime, monkeypatch, execution, scene
):
    main, _, _, plugin, studio = runtime
    batch = execution == "batch"
    prefix = "Bot selfie custom rules: no phones, watercolor style"
    plugin.config["features"]["selfie"] = {"prompt_prefix": prefix}
    bot = character(studio.store, "Bot", "red", "bot")
    manager = main.BackgroundImageTaskManager(studio.store.root / "tool-test")
    await manager.start()
    captured, prompts = [], []
    monkeypatch.setattr(
        manager, "start_worker", lambda task_id, factory: captured.append(factory)
    )
    plugin._background_manager_for_event = lambda e: (
        None if execution == "sync" else manager
    )
    plugin._build_background_delivery_target = AsyncMock(return_value=_target(main))
    plugin.debouncer = SimpleNamespace(
        llm_tool_is_duplicate=lambda *a: False, hit=lambda *a: False
    )
    monkeypatch.setattr(main, "get_images_from_event", AsyncMock(return_value=[]))
    plugin._image_segs_to_bytes = AsyncMock(return_value=[])
    plugin._plan_batch_prompt_items = AsyncMock(
        return_value=[
            main.PlannedPromptItem(
                title=str(i),
                prompt=f"planned pose {i}",
                variation_focus=["pose"],
                aspect_ratio="3:4",
            )
            for i in range(2)
        ]
    )
    plugin._describe_spooled_objects = AsyncMock(return_value=("", "skipped"))
    plugin._send_background_image_once = AsyncMock(return_value=_Event())
    plugin._wait_for_background_ack = AsyncMock()
    plugin._wait_background_send_gate = AsyncMock()
    plugin._dispatch_background_completion = AsyncMock()
    plugin._save_last_image_task_meta = AsyncMock()
    plugin._signal_llm_tool_failure = AsyncMock()
    plugin._begin_user_job = AsyncMock(return_value=True)
    plugin._end_user_job = AsyncMock()
    plugin._has_message_images = AsyncMock(return_value=False)
    plugin._finalize_llm_tool_image = AsyncMock(return_value="delivered")
    monkeypatch.setattr(main, "mark_processing", AsyncMock())

    async def edit(prompt, images, **kwargs):
        prompts.append(prompt)
        assert images == [picture("red")]
        return studio.store.asset_path(bot["looks"][0]["assets"][0])

    plugin.edit = SimpleNamespace(edit=edit)
    event = _Event()
    event.message_str = (
        scene + ("2张" if batch else "一张") if scene != "window portrait" else scene
    )
    try:
        tool = plugin.aiimg_batch_generate if batch else plugin.aiimg_generate
        result = await tool(
            event,
            prompt=event.message_str,
            mode="selfie_ref",
            character_ids=[bot["id"]],
            **({"count": 2} if batch else {}),
        )
        if execution == "sync":
            assert result == "delivered"
            assert captured == []
            plugin._finalize_llm_tool_image.assert_awaited_once()
        else:
            assert "至少需要两位" not in result.content[0].text
            task_id = json.loads(result.content[0].text)["task_id"]
            assert len(captured) == 1
            event._extras.clear()
            # A queued request must retain its accepted prefix even after edits.
            plugin.config["features"]["selfie"]["prompt_prefix"] = (
                "changed after acceptance"
            )
            await captured[0]()
            assert (await manager.get_task(task_id))["state"] == "completed"
        assert len(prompts) == (2 if batch else 1)
        assert all(prefix in prompt for prompt in prompts)
        assert all("changed after acceptance" not in prompt for prompt in prompts)
        plugin._signal_llm_tool_failure.assert_not_awaited()
    finally:
        await manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["sync", "single", "batch"])
@pytest.mark.parametrize("mode", ["reminder", "edit", "img2img", "aiedit", "auto"])
async def test_character_tools_preserve_reminder_and_existing_photo_subjects(
    runtime, monkeypatch, execution, mode
):
    from test_context_image_bridge import Peer

    main, _, _, plugin, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    requester = character(studio.store, "User", "blue")
    output_path = studio.store.asset_path(requester["looks"][0]["assets"][0])
    peer = Peer()
    peer.rows = {"ca_pair": picture("green")}
    plugin.context.context_aware = peer
    batch = execution == "batch"
    reminder = mode == "reminder"
    original = "别忘了给我拍照" if reminder else "把这张我们俩的合照换成夜景"
    expected_input = picture("blue" if reminder else "green")
    manager = main.BackgroundImageTaskManager(studio.store.root / "review-requests")
    await manager.start()
    workers = []
    monkeypatch.setattr(
        manager, "start_worker", lambda task_id, factory: workers.append(factory)
    )
    plugin._background_manager_for_event = lambda e: (
        None if execution == "sync" else manager
    )
    plugin._build_background_delivery_target = AsyncMock(return_value=_target(main))
    plugin.debouncer = SimpleNamespace(
        llm_tool_is_duplicate=Mock(return_value=False), hit=Mock(return_value=False)
    )
    monkeypatch.setattr(main, "get_images_from_event", AsyncMock(return_value=[]))
    monkeypatch.setattr(main, "mark_processing", AsyncMock())
    plugin._image_segs_to_bytes = AsyncMock(return_value=[])
    plugin._has_message_images = AsyncMock(return_value=False)
    plugin._should_auto_selfie_ref = AsyncMock(return_value=False)
    plugin._plan_batch_prompt_items = AsyncMock(
        return_value=[
            main.PlannedPromptItem(
                title=str(i), prompt="night portrait", variation_focus=["pose"]
            )
            for i in range(2)
        ]
    )
    plugin._describe_spooled_objects = AsyncMock(return_value=("", "skipped"))
    plugin._send_background_image_once = AsyncMock(return_value=_Event())
    plugin._wait_for_background_ack = AsyncMock()
    plugin._wait_background_send_gate = AsyncMock()
    plugin._dispatch_background_completion = AsyncMock()
    plugin._save_last_image_task_meta = AsyncMock()
    plugin._signal_llm_tool_failure = AsyncMock()
    plugin._begin_user_job = AsyncMock(return_value=True)
    plugin._end_user_job = AsyncMock()
    plugin._finalize_llm_tool_image = AsyncMock(return_value="delivered")
    plugin.edit.edit = AsyncMock(return_value=output_path)
    event = _Event()
    event.message_str = original
    tool = plugin.aiimg_batch_generate if batch else plugin.aiimg_generate
    args = {
        # Rewritten LLM text must not override the original request's subject.
        "prompt": "Bot portrait" if reminder else "换成夜景",
        "mode": "auto" if reminder else mode,
        **({"count": 2} if batch else {}),
    }
    try:
        if reminder:
            for wrong_ids in ([], ["self"], ["self", "me"]):
                rejected = await tool(event, **args, character_ids=wrong_ids)
                assert workers == []
                plugin.draw.generate.assert_not_awaited()
                plugin.edit.edit.assert_not_awaited()
                plugin.debouncer.llm_tool_is_duplicate.assert_not_called()
                plugin.debouncer.hit.assert_not_called()
                assert "尚未开始" in rejected.content[0].text
            args["character_ids"] = ["me"]
        else:
            args.update(reference_image_ids=["ca_pair"], reference_roles=["subject"])
        accepted = await tool(event, **args)
        if execution == "sync":
            assert accepted == "delivered"
            assert workers == []
        else:
            assert "character_ids" not in accepted.content[0].text
            receipt = json.loads(accepted.content[0].text)
            assert receipt["status"] == "accepted"
            assert len(workers) == 1
            peer.rows.clear()
            event._extras.clear()
            await workers[0]()
            assert (await manager.get_task(receipt["task_id"]))["state"] == "completed"
        assert plugin.edit.edit.await_count == (2 if batch else 1)
        for call in plugin.edit.edit.await_args_list:
            assert call.kwargs["images"] == [expected_input]
            assert call.kwargs["require_ordered_references"] is True
        plugin.draw.generate.assert_not_awaited()
        plugin._signal_llm_tool_failure.assert_not_awaited()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_studio_job_is_deduplicated_and_survives_reopen(runtime):
    _, module, _, plugin, studio = runtime
    manager = module.BackgroundImageTaskManager(
        studio.store.root / "queue", max_running=1, max_queued=2
    )
    await manager.start()
    studio.own_manager = manager
    calls = []

    async def generate(prompt, **kw):
        calls.append(prompt)
        cap = importlib.import_module(module.__package__ + ".studio_capture")
        a = studio.store.add_image(
            picture("green"), kind="history", metadata={"prompt": prompt}
        )
        cap.capture_context.get()["asset_id"] = a["id"]
        return studio.store.asset_path(a["id"])

    plugin.draw = SimpleNamespace(generate=generate)
    plugin.edit = SimpleNamespace(edit=AsyncMock())
    body = {"request_id": "test-request-01", "prompt": "a green image"}
    try:
        result = await studio.submit(body)
        assert await studio.submit(body) == result
        await asyncio.gather(*studio.tasks)
        task = await manager.get_task(result["task_id"])
        assert task["state"] == "completed"
        assert task["gallery_asset_id"]
        assert calls == ["a green image"]
        reopened = module.Studio(plugin)
        reopened.own_manager = manager
        assert await reopened.submit(body) == result
        assert calls == ["a green image"]
    finally:
        await studio.close()


@pytest.mark.asyncio
async def test_studio_batch_partial_retry_preserves_inputs_and_completed_images(
    runtime,
):
    _, module, _, plugin, studio = runtime
    manager = module.BackgroundImageTaskManager(
        studio.store.root / "batch", max_running=2, max_queued=4
    )
    await manager.start()
    studio.own_manager = manager
    ref = studio.store.add_image(picture("blue"))
    calls, running, peak = [], 0, 0
    release = asyncio.Event()
    cap = importlib.import_module(module.__package__ + ".studio_capture")

    async def edit(prompt, images, **kwargs):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        calls.append((prompt, images))
        attempt = len(calls)
        if attempt == 2:
            release.set()
        await release.wait()
        await asyncio.sleep(0)
        running -= 1
        if attempt == 2:
            raise ValueError("fixture failure")
        a = studio.store.add_image(
            picture("green"), kind="history", metadata={"prompt": prompt}
        )
        cap.capture_context.get()["asset_id"] = a["id"]
        return studio.store.asset_path(a["id"])

    plugin.edit = SimpleNamespace(edit=edit)
    body = {
        "request_id": "batch-request-01",
        "prompt": "keep cup",
        "assets": [ref["id"]],
        "count": 3,
    }
    try:
        result = await studio.submit(body)
        assert await studio.submit(body) == result
        await asyncio.gather(*studio.tasks)
        row = await manager.get_task(result["task_id"])
        assert peak == 2
        assert row["state"] == "partial"
        assert len(row["gallery_asset_ids"]) == 2
        originals = list(row["gallery_asset_ids"])
        assert len(calls) == 3
        retry_body = {"request_id": "retry-request-01", "task_id": result["task_id"]}
        retry = await studio.retry(retry_body)
        assert await studio.retry(retry_body) == retry
        await asyncio.gather(*studio.tasks)
        assert len(calls) == 4
        assert calls[-1] == calls[1]
        assert (await manager.get_task(retry["task_id"]))["state"] == "completed"
        assert (await manager.get_task(result["task_id"]))[
            "gallery_asset_ids"
        ] == originals
        assert (await manager.health_snapshot())["reservation_remaining"] == 0
    finally:
        await studio.close()


@pytest.mark.asyncio
async def test_visual_plan_review_excludes_target_face_and_freezes_wardrobe(runtime):
    import json

    _, module, _, plugin, studio = runtime
    manager = module.BackgroundImageTaskManager(
        studio.store.root / "planned", max_running=1, max_queued=4
    )
    await manager.start()
    studio.own_manager = manager
    person = character(studio.store, "User", "blue")
    target = studio.store.add_image(picture("red"))
    planner = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="vision"),
        get_model=lambda: "vision-model",
        text_chat=AsyncMock(
            return_value=SimpleNamespace(
                completion_text=json.dumps(
                    [
                        {
                            "title": "portrait",
                            "prompt": "black suit, studio, frontal",
                            "variation_focus": ["pose"],
                            "aspect_ratio": "3:4",
                        },
                        {
                            "title": "side",
                            "prompt": "black suit, studio, side view",
                            "variation_focus": ["angle"],
                            "aspect_ratio": "3:4",
                        },
                    ]
                )
            )
        ),
    )
    plugin.context.get_all_providers = lambda: [planner]
    plugin.context.get_provider_by_id = lambda key: planner if key == "vision" else None
    plugin._get_life_context_without_llm = AsyncMock(
        return_value={"outfit": "white dress"}
    )
    captured = []
    cap = importlib.import_module(module.__package__ + ".studio_capture")

    async def edit(prompt, images, **kwargs):
        captured.append((prompt, images))
        a = studio.store.add_image(picture("green"), kind="history")
        cap.capture_context.get()["asset_id"] = a["id"]
        return studio.store.asset_path(a["id"])

    plugin.edit = SimpleNamespace(edit=edit)
    body = {
        "request_id": "plan-request-01",
        "workflow": "recreate",
        "source_asset": target["id"],
        "characters": [person["id"]],
        "target_character": "",
        "planner": "vision",
        "count": 2,
        "prompt": "",
        "output": "3:4 4K",
    }
    try:
        initial = await studio.workflows.start(body)
        assert (await studio.workflows.start(body))["id"] == initial["id"]
        await asyncio.gather(*studio.workflows.tasks.values())
        plan = studio.store.document("plan", initial["id"])
        assert plan["state"] == "ready"
        assert planner.text_chat.await_count == 1
        assert not captured
        assert planner.text_chat.call_args.kwargs["image_urls"] == [
            str(studio.store.asset_path(target["id"], thumbnail="preview"))
        ]
        request = {
            **body,
            "request_id": "planned-shoot-01",
            "plan_id": plan["id"],
            "shots": plan["shots"],
            "outfits": [""],
        }
        with pytest.raises(ValueError, match="变化"):
            await studio.submit(
                {**request, "source_asset": person["looks"][0]["assets"][0]}
            )
        await studio.submit(request)
        await asyncio.gather(*studio.tasks)
        assert len(captured) == 2
        assert all(images == [picture("blue")] for _, images in captured)
        assert all("目标人物: " + person["id"] in prompt for prompt, _ in captured)
        assert all("white dress" not in prompt for prompt, _ in captured)
    finally:
        await studio.close()


@pytest.mark.asyncio
async def test_planning_failure_does_not_generate_and_is_recoverable(runtime):
    _, module, _, plugin, studio = runtime
    manager = module.BackgroundImageTaskManager(studio.store.root / "plan-failure")
    await manager.start()
    studio.own_manager = manager
    planner = SimpleNamespace(
        meta=lambda: SimpleNamespace(id="vision"),
        get_model=lambda: "vision",
        text_chat=AsyncMock(return_value=SimpleNamespace(completion_text="bad json")),
    )
    plugin.context.get_all_providers = lambda: [planner]
    plugin.context.get_provider_by_id = lambda key: planner
    source = studio.store.add_image(picture("red"))
    try:
        body = {
            "request_id": "failed-plan-01",
            "workflow": "variants",
            "source_asset": source["id"],
            "planner": "vision",
            "count": 4,
        }
        plan = await studio.workflows.start(body)
        await asyncio.gather(*studio.workflows.tasks.values())
        assert studio.store.document("plan", plan["id"])["state"] == "failed"
        assert studio.store.documents("job") == []
        studio.store.save_document(
            "plan", {"id": "interrupted-plan", "state": "planning"}
        )
        studio.workflows.recover()
        assert (
            studio.store.document("plan", "interrupted-plan")["state"] == "interrupted"
        )
    finally:
        await studio.close()


@pytest.mark.asyncio
async def test_batch_capacity_is_reserved_atomically(runtime):
    _, module, _, plugin, studio = runtime
    manager = module.BackgroundImageTaskManager(
        studio.store.root / "capacity", max_queued=2
    )
    await manager.start()
    studio.own_manager = manager
    try:
        with pytest.raises(RuntimeError, match="queue"):
            await studio.submit(
                {"request_id": "capacity-test-01", "prompt": "cup", "count": 3}
            )
        assert studio.store.documents("job") == []
        assert (await manager.health_snapshot())["reservation_remaining"] == 0
        plugin.draw.generate.assert_not_awaited()
    finally:
        await studio.close()


@pytest.mark.asyncio
async def test_studio_batch_cancel_and_restart_keep_completed_items(runtime):
    _, module, _, _, studio = runtime
    folder = studio.store.root / "batch-recovery"
    first = module.BackgroundImageTaskManager(folder)
    await first.start()
    for task_id in ("cancel-group", "restart-group"):
        await first.create_task_record(
            {
                "task_id": task_id,
                "task_kind": "studio",
                "scope_hash": "studio",
                "request_fingerprint": task_id,
                "items": [
                    {
                        "item_id": "one",
                        "state": "completed",
                        "asset_id": "saved-image",
                        "image_generated": True,
                    },
                    {"item_id": "two", "state": "running"},
                ],
            },
            reservation=1,
        )
    await first.cancel_task("cancel-group", "cancel")
    await first.close()
    second = module.BackgroundImageTaskManager(folder)
    try:
        await second.start()
        cancelled = await second.get_task("cancel-group")
        restarted = await second.get_task("restart-group")
        assert cancelled["items"][0]["asset_id"] == "saved-image"
        assert cancelled["items"][1]["state"] == "cancelled"
        assert restarted["items"][0]["asset_id"] == "saved-image"
        assert restarted["items"][1]["state"] == "interrupted"
        assert (await second.health_snapshot())["reservation_remaining"] == 0
    finally:
        await second.close()


@pytest.mark.asyncio
async def test_queued_work_does_not_inherit_previous_request_context(runtime):
    from contextvars import ContextVar

    _, module, _, _, studio = runtime
    manager = module.BackgroundImageTaskManager(
        studio.store.root / "context-queue", max_running=1
    )
    await manager.start()
    tag = ContextVar("test-request-tag")
    started, release = asyncio.Event(), asyncio.Event()

    async def first():
        started.set()
        await release.wait()
        return tag.get()

    async def second():
        return tag.get()

    try:
        tag.set("first-person")
        a = asyncio.create_task(manager.run_provider("a", first))
        await started.wait()
        tag.set("second-person")
        b = asyncio.create_task(manager.run_provider("b", second))
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.gather(a, b) == ["first-person", "second-person"]
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_studio_cancel_and_restart_never_enqueue_chat_notification(runtime):
    import sqlite3

    _, module, _, _, studio = runtime
    folder = studio.store.root / "recovery"
    first = module.BackgroundImageTaskManager(folder)
    await first.start()
    for task_id in ("studio-cancel", "studio-restart"):
        await first.create_task_record(
            {
                "task_id": task_id,
                "task_kind": "studio",
                "scope_hash": "studio",
                "request_fingerprint": task_id,
            },
            reservation=1,
        )
    await first.cancel_task("studio-cancel", "cancel")
    await first.close()
    second = module.BackgroundImageTaskManager(folder)
    try:
        recovered = await second.start()
        assert recovered == []
        assert (await second.get_task("studio-restart"))["state"] == "interrupted"
        with sqlite3.connect(second.db_path) as db:
            assert (
                db.execute("select count(*) from notification_outbox").fetchone()[0]
                == 0
            )
            assert (
                db.execute("select sum(remaining) from reservations").fetchone()[0] == 0
            )
    finally:
        await second.close()


@pytest.mark.asyncio
async def test_api_bridge_envelope_and_crop_geometry(runtime, monkeypatch):
    import sys
    import types

    _, _, _, _, studio = runtime
    request = SimpleNamespace(method="GET", query={})
    web = types.ModuleType("astrbot.api.web")
    web.request = request
    web.json_response = lambda value, status_code=200: (value, status_code)
    web.file_response = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "astrbot.api.web", web)
    result, status = await studio.handle("state")
    assert status == 200
    assert result["status"] == "ok"
    assert result["data"]["ok"] is True
    a = studio.store.add_image(picture("red"))
    request.method = "POST"
    request.json = AsyncMock(return_value={"id": a["id"], "rect": [0, 0, 0.5, 0.5]})
    result, status = await studio.handle("crop")
    assert status == 200
    cropped = result["data"]["data"]
    assert (cropped["width"], cropped["height"]) == (15, 20)
    assert studio.store.asset_path(a["id"]).is_file()
    request.json = AsyncMock(return_value={"id": a["id"], "rect": [0, 0, 2, 2]})
    assert (await studio.handle("crop"))[1] == 400


@pytest.mark.asyncio
async def test_group_portrait_without_identity_ids_stops_before_debounce(runtime):
    _, _, _, plugin, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    plugin.debouncer = None
    event = _Event()
    event.message_str = "我们合照一张"
    result = await plugin.aiimg_generate(event, prompt="我们合照", mode="selfie_ref")
    assert "character_ids" in result.content[0].text
    assert "尚未开始" in result.content[0].text


def test_clothing_reference_requires_explicit_person_and_overrides_schedule(runtime):
    _, _, chars, _, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    character(studio.store, "User", "blue")
    _, _, cast = chars.resolve_characters(
        studio.store,
        ["self", "me"],
        ["", ""],
        sender="user",
        scope="chat",
        bot_id="bot",
        life_context={"outfit": "daily clothes"},
    )
    with pytest.raises(ValueError, match="指定"):
        chars.targeted_reference_note(
            [{"role": "clothing"}], [""], cast, ["self", "me"], 2
        )
    note = chars.targeted_reference_note(
        [{"role": "clothing"}], ["me"], cast, ["self", "me"], 2
    )
    assert "人物 2" in note
    assert "参考图 3" in note
    assert "优先于" in note
    assert "不影响其他人物" in note


@pytest.mark.asyncio
async def test_character_batch_preserves_strict_prefix_planned_prompts_and_attached_ref(
    runtime, monkeypatch
):
    main, _, _, plugin, studio = runtime
    bot = character(studio.store, "Bot", "red", "bot")
    manager = main.BackgroundImageTaskManager(studio.store.root / "strict-batch-test")
    await manager.start()
    workers, planner_inputs, provider_calls = [], [], []
    monkeypatch.setattr(
        manager, "start_worker", lambda task_id, factory: workers.append(factory)
    )
    plugin._background_manager_for_event = lambda e: manager
    plugin._build_background_delivery_target = AsyncMock(return_value=_target(main))
    plugin.debouncer = SimpleNamespace(
        llm_tool_is_duplicate=lambda *a: False, hit=lambda *a: False
    )
    attached_pose = picture("green")
    monkeypatch.setattr(main, "get_images_from_event", AsyncMock(return_value=["seg"]))
    plugin._image_segs_to_bytes = AsyncMock(return_value=[attached_pose])

    async def fake_plan(**kwargs):
        planner_inputs.append(kwargs["user_prompt"])
        return [
            main.PlannedPromptItem(
                title=f"shot-{i}",
                prompt=(
                    f"严格保持参考图1中人物 1（Bot）的脸型、五官与直发不变。"
                    f"第{i}张按参考图2姿势躺姿伸腿并亲吻镜头。"
                ),
                variation_focus=["pose"],
                aspect_ratio="3:4",
            )
            for i in (1, 2)
        ]

    plugin._plan_batch_prompt_items = fake_plan
    plugin._describe_spooled_objects = AsyncMock(return_value=("", "not_needed"))
    plugin._send_background_image_once = AsyncMock(return_value=_Event())
    plugin._wait_for_background_ack = AsyncMock()
    plugin._wait_background_send_gate = AsyncMock()
    plugin._dispatch_background_completion = AsyncMock()
    plugin._save_last_image_task_meta = AsyncMock()
    plugin._signal_llm_tool_failure = AsyncMock()

    async def edit(prompt, images, **kwargs):
        provider_calls.append((prompt, list(images)))
        return studio.store.asset_path(bot["looks"][0]["assets"][0])

    plugin.edit = SimpleNamespace(edit=edit)
    event = _Event()
    event.message_str = "仿拍这张姿势2张"
    try:
        result = await plugin.aiimg_batch_generate(
            event,
            prompt="仿拍这张姿势，重点拍双腿",
            count=2,
            mode="selfie_ref",
            character_ids=[bot["id"]],
        )
        task_id = json.loads(result.content[0].text)["task_id"]
        assert len(workers) == 1
        await workers[0]()
        task = await manager.get_task(task_id)
        assert task["state"] == "completed"
        assert len(planner_inputs) == 1
        assert not planner_inputs[0].startswith(
            "严格保持参考图1中人物的脸、五官和发型不变。"
        )
        assert "参考图 2：用户随消息附带的参考图" in planner_inputs[0]
        assert len(provider_calls) == 2
        for idx, (prompt, images) in enumerate(provider_calls, start=1):
            assert images == [picture("red"), attached_pose]
            assert f"第{idx}张按参考图2姿势躺姿伸腿并亲吻镜头。" in prompt
            assert "参考图 2：用户随消息附带的参考图" in prompt
            lines = prompt.split("\n")
            assert lines[0] == "严格保持参考图1中人物的脸、五官和发型不变。"
            assert lines[-1] == "再次强调：人物的脸必须与参考图1一致。"
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_character_single_preserves_strict_prefix_prompt_and_attached_ref(
    runtime, monkeypatch
):
    main, _, _, plugin, studio = runtime
    bot = character(studio.store, "Bot", "red", "bot")
    manager = main.BackgroundImageTaskManager(studio.store.root / "strict-single-test")
    await manager.start()
    workers, provider_calls = [], []
    monkeypatch.setattr(
        manager, "start_worker", lambda task_id, factory: workers.append(factory)
    )
    plugin._background_manager_for_event = lambda e: manager
    plugin._build_background_delivery_target = AsyncMock(return_value=_target(main))
    plugin.debouncer = SimpleNamespace(
        llm_tool_is_duplicate=lambda *a: False, hit=lambda *a: False
    )
    attached_pose = picture("green")
    monkeypatch.setattr(main, "get_images_from_event", AsyncMock(return_value=["seg"]))
    plugin._image_segs_to_bytes = AsyncMock(return_value=[attached_pose])
    plugin._describe_spooled_objects = AsyncMock(return_value=("", "not_needed"))
    plugin._send_background_image_once = AsyncMock(return_value=_Event())
    plugin._wait_for_background_ack = AsyncMock()
    plugin._wait_background_send_gate = AsyncMock()
    plugin._dispatch_background_completion = AsyncMock()
    plugin._save_last_image_task_meta = AsyncMock()
    plugin._signal_llm_tool_failure = AsyncMock()
    plugin._has_message_images = AsyncMock(return_value=True)

    async def edit(prompt, images, **kwargs):
        provider_calls.append((prompt, list(images)))
        return studio.store.asset_path(bot["looks"][0]["assets"][0])

    plugin.edit = SimpleNamespace(edit=edit)
    event = _Event()
    event.message_str = "仿拍这张姿势来一张"
    user_single_line = "严格保持参考图1中人物的脸不变，亲吻嘴唇并清晰拍出修长双腿。"
    try:
        result = await plugin.aiimg_generate(
            event,
            prompt=user_single_line,
            mode="selfie_ref",
            character_ids=[bot["id"]],
        )
        task_id = json.loads(result.content[0].text)["task_id"]
        assert len(workers) == 1
        await workers[0]()
        task = await manager.get_task(task_id)
        assert task["state"] == "completed"
        assert len(provider_calls) == 1
        prompt, images = provider_calls[0]
        assert images == [picture("red"), attached_pose]
        assert user_single_line in prompt
        assert "参考图 2：用户随消息附带的参考图" in prompt
        lines = prompt.split("\n")
        assert lines[0] == "严格保持参考图1中人物的脸、五官和发型不变。"
        assert lines[-1] == "再次强调：人物的脸必须与参考图1一致。"
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_character_catalog_reminds_llm_to_pass_reference_image_ids(runtime):
    _, _, _, plugin, studio = runtime
    character(studio.store, "Bot", "red", "bot")
    req = SimpleNamespace(system_prompt="")
    await plugin.inject_character_catalog(_Event(), req)
    assert "reference_image_ids" in req.system_prompt
    assert "reference_roles" in req.system_prompt


def test_character_note_trims_leaked_other_outfit_and_full_day_schedule(runtime):
    from datetime import datetime

    _, _, chars, _, studio = runtime
    bot = character(studio.store, "吱吱", "red", "bot")
    user = character(studio.store, "木有知", "blue")
    leaked_outfit = (
        "吱吱穿炭黑色大廓形斜肩针织毛衣配酒红咬唇妆，光腿赤脚。"
        "木有知今日穿搭以清甜温柔为主，浅米白色真丝吊带裙配针织开衫。"
    )
    full_schedule = (
        "09:30-10:30 主卧自然醒来吃早饭。\n"
        "12:00-13:30 在客厅沙发休息。\n"
        "17:30-20:00 穿毛呢大衣外出吃粤式打边炉。\n"
        "21:30-23:30 回家吃草莓敷面膜。"
    )
    _, note, cast = chars.resolve_characters(
        studio.store,
        ["self", "me"],
        ["", "浅米白色吊带裙"],
        sender="user",
        scope="chat",
        bot_id="bot",
        life_context={"outfit": leaked_outfit, "schedule": full_schedule},
    )
    assert bot["id"] not in note
    assert user["id"] not in note
    assert '"outfit_source"' not in note
    assert "木有知今日穿搭" not in note
    assert "浅米白色吊带裙" in note
    assert "炭黑色大廓形斜肩针织毛衣" in note
    slot_noon = chars._extract_relevant_schedule(
        full_schedule, now=datetime(2026, 12, 9, 12, 25)
    )
    assert "客厅沙发" in slot_noon
    assert "粤式打边炉" not in slot_noon
    assert "敷面膜" not in slot_noon
    assert len(cast) == 2


@pytest.mark.asyncio
async def test_character_batch_children_use_lean_contract_and_reference_labels(
    runtime, monkeypatch
):
    main, _, _, plugin, studio = runtime
    bot = character(studio.store, "吱吱", "red", "bot")
    character(studio.store, "木有知", "blue")
    plugin._get_life_context_without_llm = AsyncMock(
        return_value={
            "outfit": (
                "吱吱穿炭黑色斜肩针织毛衣，微卷长发，傍晚穿毛呢大衣。"
                "木有知今日穿搭为浅米白色真丝吊带裙。"
            ),
            "schedule": (
                "09:30-10:30 主卧自然醒。\n"
                "12:00-13:30 客厅午休。\n"
                "17:30-20:00 粤式打边炉晚餐。\n"
                "21:30-23:30 敷面膜睡觉。"
            ),
        }
    )
    manager = main.BackgroundImageTaskManager(studio.store.root / "lean-batch-test")
    await manager.start()
    workers, provider_calls, planner_inputs = [], [], []
    monkeypatch.setattr(
        manager, "start_worker", lambda task_id, factory: workers.append(factory)
    )
    plugin._background_manager_for_event = lambda e: manager
    plugin._build_background_delivery_target = AsyncMock(return_value=_target(main))
    plugin.debouncer = SimpleNamespace(
        llm_tool_is_duplicate=lambda *a: False, hit=lambda *a: False
    )
    monkeypatch.setattr(main, "get_images_from_event", AsyncMock(return_value=[]))
    plugin._image_segs_to_bytes = AsyncMock(return_value=[])
    plugin._describe_spooled_objects = AsyncMock(return_value=("", "not_needed"))
    plugin._send_background_image_once = AsyncMock(return_value=_Event())
    plugin._wait_for_background_ack = AsyncMock()
    plugin._wait_background_send_gate = AsyncMock()
    plugin._dispatch_background_completion = AsyncMock()
    plugin._save_last_image_task_meta = AsyncMock()
    plugin._signal_llm_tool_failure = AsyncMock()

    async def fake_plan(**kwargs):
        planner_inputs.append(kwargs["user_prompt"])
        return [
            main.PlannedPromptItem(
                title=f"镜头{i}",
                prompt=f"周三中午客厅，人物 1 (吱吱) 黑长直发穿炭黑斜肩毛衣，人物 2 (木有知) 穿米白吊带裙，姿态 {i}",
                variation_focus=["pose"],
                aspect_ratio="3:4" if i == 1 else "4:3",
            )
            for i in (1, 2)
        ]

    plugin._plan_batch_prompt_items = fake_plan

    async def edit(prompt, images, **kwargs):
        provider_calls.append((prompt, list(images), dict(kwargs)))
        return studio.store.asset_path(bot["looks"][0]["assets"][0])

    plugin.edit = SimpleNamespace(edit=edit)
    event = _Event()
    event.message_str = "拍2张我们俩客厅合照，黑长直发"
    try:
        result = await plugin.aiimg_batch_generate(
            event,
            prompt="周三中午客厅亲密合照，黑长直发",
            count=2,
            mode="edit",
            character_ids=["self", "me"],
            character_outfits=["", "浅米白色吊带裙"],
        )
        task_id = json.loads(result.content[0].text)["task_id"]
        assert len(workers) == 1
        await workers[0]()
        task = await manager.get_task(task_id)
        assert task["state"] == "completed"
        assert len(planner_inputs) == 1
        assert "炭黑色斜肩针织毛衣" in planner_inputs[0]
        assert len(provider_calls) == 2
        for prompt, images, kwargs in provider_calls:
            assert len(images) == 2
            assert len(prompt) < 600
            assert "微卷长发" not in prompt
            assert "毛呢大衣" not in prompt
            assert "粤式打边炉" not in prompt
            assert "敷面膜" not in prompt
            assert "专属身份图" not in prompt
            assert bot["id"] not in prompt
            labels = kwargs.get("reference_labels")
            assert isinstance(labels, list) and len(labels) == 2
            assert "Person 1 (吱吱)" in labels[0]
            assert "Person 2 (木有知)" in labels[1]
    finally:
        await manager.close()
