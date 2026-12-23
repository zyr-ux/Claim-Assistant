from typing import NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query

from claim_assistant.api.dependencies import get_user_role
from claim_assistant.models import Thread, ThreadMessage
from claim_assistant.repositories.thread_repository import (
    append_thread_message,
    create_thread,
    delete_thread,
    get_thread,
    get_thread_messages,
    list_threads,
    update_thread_meta,
)
from claim_assistant.schemas.api import (
    AppendMessageRequest,
    CreateThreadRequest,
    DeleteThreadResponse,
    ThreadListResponse,
    ThreadMessageListResponse,
    ThreadMessageResponse,
    ThreadResponse,
    UpdateThreadRequest,
)

router = APIRouter(prefix="/threads", tags=["threads"])


def _raise_thread_not_found() -> NoReturn:
    raise HTTPException(
        status_code=404,
        detail={"error_code": "THREAD_NOT_FOUND", "message": "Thread not found"},
    )


@router.get("", response_model=ThreadListResponse, dependencies=[Depends(get_user_role)])
def list_threads_endpoint(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, list[Thread]]:
    return {"threads": list_threads(limit=limit)}


@router.post("", status_code=201, response_model=ThreadResponse)
def create_thread_endpoint(
    body: CreateThreadRequest,
    role: str = Depends(get_user_role),
) -> Thread:
    return create_thread(
        mode=body.mode,
        role=role,
        title=body.title,
        claim_id=body.claim_id,
    )


@router.get("/{thread_id}", response_model=ThreadResponse, dependencies=[Depends(get_user_role)])
def get_thread_endpoint(thread_id: str) -> Thread:
    thread = get_thread(thread_id=thread_id)
    if thread is None:
        _raise_thread_not_found()
    return thread


@router.patch("/{thread_id}", response_model=ThreadResponse, dependencies=[Depends(get_user_role)])
def update_thread_endpoint(
    thread_id: str,
    body: UpdateThreadRequest,
) -> Thread:
    thread = update_thread_meta(
        thread_id=thread_id,
        title=body.title,
        claim_id=body.claim_id,
    )
    if thread is None:
        _raise_thread_not_found()
    return thread


@router.delete("/{thread_id}", dependencies=[Depends(get_user_role)])
def delete_thread_endpoint(thread_id: str) -> DeleteThreadResponse:
    deleted = delete_thread(thread_id=thread_id)
    if not deleted:
        _raise_thread_not_found()
    return DeleteThreadResponse(deleted=True, thread_id=thread_id)


@router.get("/{thread_id}/messages", response_model=ThreadMessageListResponse, dependencies=[Depends(get_user_role)])
def get_thread_messages_endpoint(thread_id: str) -> dict[str, list[ThreadMessage]]:
    if get_thread(thread_id=thread_id) is None:
        _raise_thread_not_found()
    return {"messages": get_thread_messages(thread_id=thread_id)}


@router.post(
    "/{thread_id}/messages",
    status_code=201,
    response_model=ThreadMessageResponse,
    dependencies=[Depends(get_user_role)],
)
def append_thread_message_endpoint(
    thread_id: str,
    body: AppendMessageRequest,
) -> ThreadMessage:
    message = append_thread_message(
        thread_id=thread_id,
        sender=body.sender,
        content=body.content,
        payload=body.payload,
    )
    if message is None:
        _raise_thread_not_found()
    return message
