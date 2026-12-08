"""Record generation results without turning archive errors into paid retries."""

import asyncio
import logging
from contextvars import ContextVar

logger = logging.getLogger("astrbot")

capture_context = ContextVar("aiimg_studio_capture", default={})
_pending_capture_tasks: set[asyncio.Task] = set()


async def capture_result(
    store,
    path,
    *,
    prompt,
    provider,
    model,
    output,
    mode,
    context_snapshot=None,
):
    base_context = (
        dict(context_snapshot)
        if context_snapshot is not None
        else dict(capture_context.get())
    )
    metadata = {
        **{k: v for k, v in base_context.items() if k != "asset_id"},
        "prompt": prompt,
        "provider": provider,
        "model": model,
        "output": str(output),
        "mode": mode,
    }

    def save():
        return store.add_image(path.read_bytes(), kind="history", metadata=metadata)

    asset = await asyncio.to_thread(save)
    if context_snapshot is None:
        context = capture_context.get()
        if context:
            context["asset_id"] = asset["id"]
    return asset


async def capture_result_for_delivery(
    store,
    path,
    *,
    prompt,
    provider,
    model,
    output,
    mode,
):
    """Archive synchronously for Studio jobs and asynchronously for chat delivery."""
    context = capture_context.get()
    if context.get("job_id"):
        return await capture_result(
            store,
            path,
            prompt=prompt,
            provider=provider,
            model=model,
            output=output,
            mode=mode,
        )

    snapshot = dict(context)

    async def _run_background_archive():
        try:
            await capture_result(
                store,
                path,
                prompt=prompt,
                provider=provider,
                model=model,
                output=output,
                mode=mode,
                context_snapshot=snapshot,
            )
        except Exception as exc:
            logger.warning("[studio] archive failed: %s", type(exc).__name__)

    task = asyncio.create_task(_run_background_archive())
    _pending_capture_tasks.add(task)
    task.add_done_callback(_pending_capture_tasks.discard)
    return None


async def drain_pending_captures() -> None:
    """Await all currently scheduled background studio archive tasks."""
    if not _pending_capture_tasks:
        return
    await asyncio.gather(*tuple(_pending_capture_tasks), return_exceptions=True)
