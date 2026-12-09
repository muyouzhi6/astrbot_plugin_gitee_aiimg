"""Resolve named people into immutable, individually bound image references."""

from __future__ import annotations

from datetime import datetime
import re

from .image_reference_bridge import ReferenceSelection, validate_inputs

_SCHEDULE_SLOT_RE = re.compile(
    r"^\s*(\d{1,2})[:：](\d{2})(?:\s*[-~～至到]\s*(\d{1,2})[:：](\d{2}))?\s*(.*)$"
)


def _trim_at_sentence(text: str, max_chars: int) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    for sep in ("。", "；", "！", "？", ".", ";", "，", ","):
        idx = window.rfind(sep)
        if idx >= max_chars // 2:
            return window[: idx + 1].strip()
    return window.rstrip()


def _trim_bot_life_outfit(
    outfit: str, other_names: list[str], *, max_chars: int = 600
) -> str:
    """Keep only Bot's own concise outfit from life_scheduler without leaking others."""
    text = str(outfit or "").strip()
    if not text:
        return ""
    for name in other_names:
        escaped = re.escape(str(name or "").strip())
        if not escaped:
            continue
        match = re.search(
            rf"(?:^|[。！？!?\n])\s*{escaped}\s*(?:今日|今天|目前|当前)?(?:的)?(?:穿搭|穿着|造型|服装)",
            text,
        )
        if match and match.start() > 0:
            text = text[: match.start() + (1 if text[match.start()] in "。！？!?" else 0)].strip()
    return _trim_at_sentence(text, max_chars)


def _extract_relevant_schedule(
    schedule: str, *, now: datetime | None = None, max_chars: int = 160
) -> str:
    """Extract only the current time slot from a multi-slot full-day itinerary."""
    text = str(schedule or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    slots: list[tuple[int, int, str]] = []
    for line in lines:
        match = _SCHEDULE_SLOT_RE.match(line)
        if not match:
            continue
        sh, sm = int(match.group(1)), int(match.group(2))
        start_min = sh * 60 + sm
        if match.group(3) is not None and match.group(4) is not None:
            end_min = int(match.group(3)) * 60 + int(match.group(4))
        else:
            end_min = start_min + 120
        slots.append((start_min, end_min, line))
    if len(slots) >= 2:
        current = now or datetime.now()
        now_min = current.hour * 60 + current.minute
        chosen = ""
        for start_min, end_min, line in slots:
            if start_min <= now_min < end_min:
                chosen = line
                break
        if not chosen:
            earlier = [line for start_min, _, line in slots if start_min <= now_min]
            chosen = earlier[-1] if earlier else slots[0][2]
        return _trim_at_sentence(chosen, max_chars)
    return _trim_at_sentence(text, max_chars)


def build_batch_child_portrait_contract(
    resolved,
    *,
    custom_bot_prefix: str = "",
    targeted_note: str = "",
) -> str:
    """Build a lean identity-only binding block for planned batch child shots."""
    cast = list(resolved or [])
    if not cast:
        return ""
    lines = [f"人物绑定清单 (数据, 共 {len(cast)} 位不同人物, 每位均须出镜且只出现一次):"]
    for c in cast:
        refs = ", ".join(str(i) for i in c["reference_indices"])
        lines.append(
            f"- 人物 {c['actor']} ({c['name']}) -> 参考图 {refs}: "
            "仅锁定该人的脸、五官、脸型与年龄感, 不复制原图服装和背景."
        )
    lines.append(
        "身份约束: 严格按编号绑定各人面部身份, 不同人物不融合、不互换脸; "
        "参考图中的背景路人、雕像、海报与文字不入镜; 只出现以上人物, 不拼图."
    )
    contract = "\n".join(lines)
    if targeted_note and targeted_note.strip():
        contract += "\n" + targeted_note.strip()
    if custom_bot_prefix and custom_bot_prefix.strip():
        contract = custom_bot_prefix.strip() + "\n\n" + contract
    return contract


def character_request_error(catalog, ids, *, message, prompt, mode, reference_roles):
    """Check explicit subjects before any reference lookup or paid request.

    Only high-confidence phrases constrain the cast. The original message,
    not an LLM's rewritten first-person prompt, defines who "me" means.
    """
    if not catalog:
        return ""
    text = str(message or prompt or "").strip()
    text = "，".join(
        clause
        for clause in re.split(r"[,，。;；!?！？\n]", text)
        if not re.search(
            r"(?:不要|别(?!忘)|不用|不需要|不想).*(?:拍|照|同框|入镜)", clause
        )
    )
    group_pattern = r"合照|合影|同框|一起拍|我们俩|我俩|咱俩"
    group = bool(re.search(group_pattern, text))
    named = {
        c["id"]
        for c in catalog
        if c["kind"] == "person"
        and c["name"] in text
        and not re.search(
            re.escape(c["name"]) + r"\s*(?:来)?(?:给|帮|替).{0,12}拍", text
        )
        and (
            group or not re.match(r"^\s*" + re.escape(c["name"]) + r"\s*[，:：]", text)
        )
    }
    pair = bool(
        re.search(r"我(?:和|跟|与)你|你(?:和|跟|与)我|我们(?:俩|两个)?|咱俩|我俩", text)
        and (group or "拍" in text)
    ) or bool(re.search(r"(?:和|跟|与)我\s*(?:一起)?(?:合照|合影|同框|自拍)", text))
    named_pair = {
        c["id"]
        for c in catalog
        if re.search(r"我\s*(?:和|跟|与)\s*" + re.escape(c["name"]), text)
        and (group or "拍" in text)
    }
    requester = bool(
        re.search(
            r"拍(?:一拍|一下)?我(?!们|的)|(?:给|帮)我拍(?:一|几|两|\d+)?张?(?:照片|照|写真|生活照)"
            r"|(?:给|帮)我拍(?:一|几|两|\d+)?张?(?:$|，)"
            r"|我的(?:自拍|照片|写真|生活照|肖像)",
            text,
        )
    ) or bool(
        group and re.search(r"(?:给|帮)我拍(?:一|几|两|\d+)?张?\s*(?:和|跟|与)", text)
    )
    required = named | named_pair
    if requester or pair or named_pair:
        required.add("me")
    if pair and not named:
        required.add("self")
    # A single person posing with a pet is not a two-person portrait. Match
    # complete clauses so another requested human group still gets checked;
    # registered people take precedence over an animal's common name.
    actor_names = "|".join(re.escape(c["name"]) for c in catalog)
    pet_group_pattern = (
        rf"(?:请)?(?P<actor>你|我|{actor_names})\s*(?:和|跟|与)\s*"
        r"(?P<pet>(?:这只|那只|一只)?(?:猫咪|小猫|猫|狗狗|小狗|狗|宠物))\s*"
        r"(?:一起拍(?:[一两几\d]+张)?(?:照片|照)?"
        r"|(?:拍(?:[一两几\d]+张)?)?(?:合照|合影)|同框)"
    )
    human_group_clauses = []
    for clause in text.split("，"):
        pet_group = re.fullmatch(pet_group_pattern, clause.strip())
        if pet_group and not any(
            c["kind"] == "person" and c["name"] in pet_group["pet"] for c in catalog
        ):
            if pet_group["actor"] == "我":
                required.add("me")
            continue
        human_group_clauses.append(clause)
    people_group = bool(re.search(group_pattern, "，".join(human_group_clauses))) and (
        bool(required) or "object" not in (reference_roles or [])
    )

    # Editing an existing group image does not require recasting its people.
    image_edit = (
        mode in {"edit", "img2img", "aiedit", "auto"}
        and "subject" in (reference_roles or [])
        and bool(re.search(r"这张|原图|上图|这幅|图中", text))
        and bool(re.search(r"改|换|修|调整|编辑", text))
    )
    if not ids:
        if not image_edit and (required or people_group):
            return (
                "尚未开始生成. 请补充全部出镜人物的 character_ids 后重新调用: "
                "仅拍发言者用 [me], Bot 与发言者合照用 [self,me], 指定他人用人物 ID. "
                "参考图 ID 不能代替人物身份, selfie_ref 仅用于 Bot 单人."
            )
        return ""
    if not isinstance(ids, list) or any(not isinstance(key, str) for key in ids):
        return "character_ids 必须为人物 ID 字符串数组; 尚未开始生成."
    aliases = {key: c["id"] for c in catalog for key in (c["id"], c["name"])}
    for alias, matches in (
        ("me", [c for c in catalog if c.get("is_requester")]),
        ("self", [c for c in catalog if c["kind"] == "bot"]),
    ):
        if len(matches) == 1:
            aliases[alias] = matches[0]["id"]
    if "me" in (required | set(ids)) and "me" not in aliases:
        return (
            "当前发言者尚未绑定唯一的本人身份. 请在形象库填写此人物的“本人用户 ID”; "
            "“允许使用的用户 ID”只是权限, 不代表本人. 不得改用 Bot 自拍代替, 尚未开始生成."
        )
    selected = {aliases.get(key, key) for key in ids}
    expected = {aliases.get(key, key) for key in required}
    if people_group and not image_edit and len(selected) < 2:
        return "原请求是合照, 至少需要两位出镜人物; 请补充 character_ids, 尚未开始生成."
    if not expected.issubset(selected):
        return (
            "出镜人物与原始请求不符, 尚未开始生成. 不得漏掉人物或用自拍代替: "
            "仅拍发言者用 [me], Bot 与发言者合照用 [self,me], 指定他人用对应 ID. "
            "请保留原请求并修正 character_ids 和逐人 character_outfits 后重新调用."
        )
    if (
        requester
        and not group
        and not named
        and not named_pair
        and selected != expected
    ):
        return (
            "原请求只给发言者拍照, 摄影者不入镜; 请用 character_ids=[me], 尚未开始生成."
        )
    return ""


def character_allowed(character, *, sender, scope, bot_id):
    if character.get("kind") == "bot":
        return not character.get("bot_id") or character["bot_id"] == bot_id
    return bool(
        sender
        and sender in character.get("allowed_senders", [])
        and (not character.get("scopes") or scope in character["scopes"])
    )


def validate_character(store, data):
    data = dict(data)
    name = str(data.get("name", "")).strip()
    if not name or len(name) > 40:
        raise ValueError("人物名称需为 1 至 40 个字")
    kind = data.get("kind")
    if kind not in {"bot", "person"}:
        raise ValueError("请选择 Bot 或其他人物")
    data["owner_sender"] = str(data.get("owner_sender") or "").strip()
    for field in ("allowed_senders", "scopes"):
        if not isinstance(data.get(field, []), list) or any(
            not isinstance(x, str) for x in data.get(field, [])
        ):
            raise ValueError("人物使用范围格式错误")
    if (
        kind == "person"
        and not data.get("allowed_senders")
        and data.get("owner_sender")
    ):
        data["allowed_senders"] = [str(data["owner_sender"])]
    if kind == "person" and not data.get("allowed_senders"):
        raise ValueError("请填写可使用此人物的用户 ID")
    looks = data.get("looks", [])
    if not isinstance(looks, list) or not 1 <= len(looks) <= 30:
        raise ValueError("请为人物添加至少一套形象")
    names = set()
    for look in looks:
        title = str(look.get("name", "")).strip()
        if not title or len(title) > 40 or title in names:
            raise ValueError("形象名称不能为空或重复")
        names.add(title)
        ids = look.get("assets", [])
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 4
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("每套形象选择 1 至 4 张不同的身份参考图")
        for asset_id in ids:
            store.asset_path(asset_id)
    if data.get("active_look") not in names:
        raise ValueError("请选择默认形象")
    for c in store.documents("character"):
        if c["id"] != data.get("id") and c["name"] == name:
            raise ValueError("已有同名人物, 请使用不同名称")
        if c["id"] == data.get("id"):
            continue
        if (
            kind == "person"
            and data.get("owner_sender")
            and c.get("owner_sender") == data["owner_sender"]
        ):
            raise ValueError("此用户已有身份, 请在同一人物中添加多套形象")
        if (
            kind == "bot"
            and c.get("kind") == "bot"
            and (
                not c.get("bot_id")
                or not data.get("bot_id")
                or c["bot_id"] == data["bot_id"]
            )
        ):
            raise ValueError("此 Bot 已有身份, 请添加形象或绑定不同 Bot 账号")
    return dict(data, name=name)


def resolve_characters(
    store,
    ids,
    outfits,
    *,
    sender,
    scope,
    bot_id,
    life_context,
    administrator=False,
    include_schedule: bool = True,
):
    if not isinstance(ids, list) or not 1 <= len(ids) <= 4 or len(set(ids)) != len(ids):
        raise ValueError("请选择 1 至 4 位不同人物")
    if (
        not isinstance(outfits, list)
        or len(outfits) != len(ids)
        or any(not isinstance(s, str) or len(s) > 2000 for s in outfits)
    ):
        raise ValueError("请为每位人物分别提供穿搭描述, 未指定时填空字符串")
    library = store.documents("character")
    allowed = (
        library
        if administrator
        else [
            c
            for c in library
            if character_allowed(c, sender=sender, scope=scope, bot_id=bot_id)
        ]
    )
    resolved, images, sources, hashes = [], [], [], set()
    for key, outfit in zip(ids, outfits):
        if key == "me":
            matches = [
                c
                for c in allowed
                if c.get("kind") == "person" and c.get("owner_sender") == sender
            ]
        elif key == "self":
            matches = [
                c
                for c in allowed
                if c.get("kind") == "bot"
                and (not c.get("bot_id") or c["bot_id"] == bot_id)
            ]
        else:
            matches = [c for c in allowed if key in {c["id"], c["name"]}]
        if len(matches) != 1:
            if key == "me":
                raise ValueError(
                    "发言者未绑定唯一的本人身份或无权使用; 请检查形象库“本人用户 ID”和使用权限, 不得改用 Bot 自拍"
                )
            raise ValueError(f"人物 {key} 未配置, 无权使用或存在多个匹配; 不得猜测身份")
        c = matches[0]
        if c["id"] in {r["id"] for r in resolved}:
            raise ValueError("同一人物不能以不同名称重复加入")
        selected = store.document("appearance", scope + ":" + c["id"])
        look_name = selected["look"] if selected else c["active_look"]
        look = next((x for x in c["looks"] if x["name"] == look_name), None)
        if not look:
            raise ValueError("所选形象已变更, 请重新选择")
        actor = len(resolved) + 1
        indices = []
        actor_hashes = set()
        for asset_id in look["assets"]:
            asset = store.asset(asset_id)
            if asset["sha256"] in hashes:
                raise ValueError("不同人物使用了相同身份图, 请分别配置清晰的单人参考图")
            actor_hashes.add(asset["sha256"])
            images.append(store.asset_path(asset_id).read_bytes())
            indices.append(len(images))
            sources.append(
                {
                    "id": asset_id,
                    "role": "subject",
                    "sha256": asset["sha256"],
                    "character_id": c["id"],
                    "character_name": c["name"],
                    "actor": actor,
                }
            )
        hashes.update(actor_hashes)
        wardrobe_source = "request" if outfit.strip() else "unspecified"
        wardrobe = outfit.strip()
        if not wardrobe and c["kind"] == "bot":
            wardrobe = str(life_context.get("outfit") or "").strip()
            wardrobe_source = "life_scheduler" if wardrobe else "unspecified"
        if not wardrobe:
            wardrobe = (
                "按用户语义为此人单独设计合适穿搭, 不照搬其他人物或身份参考照片中的衣服"
            )
        resolved.append(
            {
                "id": c["id"],
                "name": c["name"],
                "kind": c["kind"],
                "look": look_name,
                "actor": actor,
                "reference_indices": indices,
                "outfit": wardrobe,
                "outfit_source": wardrobe_source,
            }
        )
    validate_inputs(images)
    other_names = [c["name"] for c in resolved if c["kind"] != "bot"]
    binding_lines = [
        f"人物绑定清单 (数据, 共 {len(resolved)} 位不同人物, 每位均须出镜且只出现一次):"
    ]
    for c in resolved:
        refs = ", ".join(str(i) for i in c["reference_indices"])
        if c["outfit_source"] == "life_scheduler":
            wardrobe_text = _trim_bot_life_outfit(c["outfit"], other_names)
            outfit_part = f"默认穿搭(用户要求优先): {wardrobe_text}" if wardrobe_text else ""
        elif c["outfit_source"] == "request":
            outfit_part = f"穿搭: {c['outfit']}"
        else:
            outfit_part = "穿搭: 按用户语义单独搭配, 不照搬他人或参考图衣服"
        entry = f"- 人物 {c['actor']} ({c['name']}) -> 参考图 {refs}"
        if outfit_part:
            entry += f"; {outfit_part}"
        binding_lines.append(entry)
    binding_lines.append(
        "身份约束: 严格按编号绑定各人参考图中的脸、五官、脸型与年龄感, 不复制原图服装或背景; "
        "不同人物保持各自五官, 不平均、不融合、不互换脸; 不得根据姓名或代词另造通用人脸; "
        "参考图中的背景路人、雕像、海报与文字不入镜; 只出现清单中的人物, 摄影者不自动入镜, 不拼图."
    )
    note = "\n".join(binding_lines)
    if (
        include_schedule
        and any(c["kind"] == "bot" for c in resolved)
        and life_context.get("schedule")
    ):
        schedule_snippet = _extract_relevant_schedule(str(life_context["schedule"]))
        if schedule_snippet:
            note += "\nBot 当前日程参考 (未指定场景时参考): " + schedule_snippet
    return ReferenceSelection(tuple(images), tuple(sources)), note, resolved


def targeted_reference_note(sources, targets, cast, aliases, offset):
    targets = targets or [""] * len(sources)
    if not isinstance(targets, list) or len(targets) != len(sources):
        raise ValueError("参考图人物绑定必须与参考图逐一对应")
    lookup = {
        key: c for alias, c in zip(aliases, cast) for key in (alias, c["id"], c["name"])
    }
    notes = []
    for index, (source, target) in enumerate(zip(sources, targets), offset + 1):
        role = source.get("role")
        if role in {"clothing", "pose"}:
            actor = lookup.get(target) if isinstance(target, str) else None
            if actor is None and len(cast) == 1 and not target:
                actor = cast[0]
            if actor is None:
                raise ValueError("多人照片的服装/姿态参考必须指定对应人物, 不得猜测")
            usage = (
                "服装, 只提取版型、颜色、材质和穿法"
                if role == "clothing"
                else "动作与姿态"
            )
            notes.append(
                f"参考图 {index} 只用于人物 {actor['actor']} ({actor['name']}) 的{usage}. 不提取该参考图人脸, 不影响其他人物."
            )
            if role == "clothing":
                notes.append(
                    f"人物 {actor['actor']} 的这张服装参考优先于清单中的日程/默认穿搭, 同时保留用户对该人衣服的明确修改要求."
                )
        elif role == "subject":
            notes.append(
                f"参考图 {index} 用于原图构图和编辑内容, 出镜身份仍严格采用人物绑定清单, 不额外复制其中人脸."
            )
    return "\n".join(notes)
