from typing import Any, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query

from claim_assistant.api.dependencies import get_user_role
from claim_assistant.repositories.thread_repository import (
    append_thread_message,
    create_thread,
    delete_thread,
    get_thread,
    get_thread_messages,
    list_threads,
    update_thread_meta,
)
from claim_assistant.schemas.api import AppendMessageRequest, CreateThreadRequest, UpdateThreadRequest

router = APIRouter(prefix="/threads", tags=["threads"])


def _raise_thread_not_found() -> NoReturn:
    raise HTTPException(
        status_code=404,
        detail={"error_code": "THREAD_NOT_FOUND", "message": "Thread not found"},
    )


@router.get("", dependencies=[Depends(get_user_role)])
def list_threads_endpoint(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    threads = list_threads(limit=limit)
    return {"threads": threads}


@router.post("", status_code=201)
def create_thread_endpoint(
    body: CreateThreadRequest,
    role: str = Depends(get_user_role),
) -> dict[str, Any]:
    thread = create_thread(
        mode=body.mode,
        role=role,
        title=body.title,
        claim_id=body.claim_id,
    )
    return thread


@router.get("/{thread_id}", dependencies=[Depends(get_user_role)])
def get_thread_endpoint(thread_id: str) -> dict[str, Any]:
    thread = get_thread(thread_id=thread_id)
    if thread is None:
        _raise_thread_not_found()
    return thread


@router.patch("/{thread_id}", dependencies=[Depends(get_user_role)])
def update_thread_endpoint(
    thread_id: str,
    body: UpdateThreadRequest,
) -> dict[str, Any]:
    thread = update_thread_meta(
        thread_id=thread_id,
        title=body.title,
        claim_id=body.claim_id,
    )
    if thread is None:
        _raise_thread_not_found()
    return thread


@router.delete("/{thread_id}", dependencies=[Depends(get_user_role)])
def delete_thread_endpoint(thread_id: str) -> dict[str, Any]:
    deleted = delete_thread(thread_id=thread_id)
    if not deleted:
        _raise_thread_not_found()
    return {"deleted": True, "thread_id": thread_id}


@router.get("/{thread_id}/messages", dependencies=[Depends(get_user_role)])
def get_thread_messages_endpoint(thread_id: str) -> dict[str, Any]:
    thread = get_thread(thread_id=thread_id)
    if thread is None:
        _raise_thread_not_found()
    messages = get_thread_messages(thread_id=thread_id)
    return {"messages": messages}


@router.post("/{thread_id}/messages", status_code=201, dependencies=[Depends(get_user_role)])
def append_thread_message_endpoint(
    thread_id: str,
    body: AppendMessageRequest,
) -> dict[str, Any]:
    message = append_thread_message(
        thread_id=thread_id,
        sender=body.sender,
        content=body.content,
        payload=body.payload,
    )
    if message is None:
        _raise_thread_not_found()
    return message
