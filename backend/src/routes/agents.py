import asyncio
import json

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import StreamingResponse

from src.agents.user_query_agent import UserQueryAgent
from src.logging import logger
from src.schemas.agents import QueryRequestSchema
from src.schemas.enums import EventType
from src.workflows.utils import send_stream_event

router = APIRouter(
    prefix="/agents",
    tags=["agents"],
    responses={404: {"description": "Not found"}},
)
# asyncio keeps only weak references to tasks, so hold them until they finish
running_tasks: set[asyncio.Task] = set()


@router.post("/query")
async def user_chat(
    request: Request,
    chat_schema: QueryRequestSchema,
    background_tasks: BackgroundTasks,
):
    """
    Handles product searches and questions about a product.
    Streams events as newline-delimited JSON.
    """
    message_queue = asyncio.Queue()

    async def message_streamer():
        while (message := await message_queue.get()) is not None:
            yield json.dumps(message) + "\n"

    async def run_agent():
        try:
            await UserQueryAgent(
                ai=request.app.state.ai,
                user_query=chat_schema.user_query,
                user_id=request.state.user_id,
                product_id=chat_schema.product_id,
                message_queue=message_queue,
                background_tasks=background_tasks,
            ).run()
        except Exception:
            logger.exception("Error while processing the user query")
            await send_stream_event(
                {"message": "Something went wrong. Please try again."},
                EventType.ERROR.value,
                chat_schema.product_id,
                message_queue,
            )
        finally:
            await message_queue.put(None)  # end of stream

    task = asyncio.create_task(run_agent())
    running_tasks.add(task)
    task.add_done_callback(running_tasks.discard)
    return StreamingResponse(message_streamer(), media_type="application/x-ndjson")
