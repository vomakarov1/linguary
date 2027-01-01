"""Book glossary review endpoints (API-01, PRD § 11-12, § 21.3)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from linguary.application.glossary_review import GlossaryNotFoundError
from linguary.application.use_cases.approve_glossary import (
    GlossaryDecisionCommand,
    GlossaryNoteCommand,
)
from linguary.web.dependencies import CurrentApplication
from linguary.web.schemas import (
    GlossaryDecisionRequest,
    GlossaryItemResponse,
    GlossaryNoteRequest,
    GlossaryReviewResponse,
)
from linguary.web.views import render, wants_html

router = APIRouter(prefix="/books/{book_id}/glossary", tags=["glossary"])


@router.get("", response_model=GlossaryReviewResponse)
def get_glossary(
    request: Request, application: CurrentApplication, book_id: str
) -> GlossaryReviewResponse | object:
    """Book glossary; after processing starts, it is read-only."""
    review = application.approve_glossary.review(book_id)
    response = GlossaryReviewResponse.of_review(review)
    if wants_html(request):
        return render(
            request,
            "books/glossary.html",
            page="glossary",
            data=response,
            book_status=review.book_status.value if review.book_status else None,
        )
    return response


@router.post("/accept-all", response_model=GlossaryReviewResponse)
def accept_all_required_items(
    request: Request, application: CurrentApplication, book_id: str
) -> GlossaryReviewResponse | RedirectResponse:
    """Accept suggested translations for all required unresolved items."""
    application.approve_glossary.accept_all_awaiting(book_id)
    if wants_html(request):
        return RedirectResponse(
            url=f"/books/{book_id}/glossary", status_code=303
        )
    return GlossaryReviewResponse.of_review(application.approve_glossary.review(book_id))


async def _has_ipa_field(request: Request) -> bool:
    # FastAPI resolves an explicitly empty optional form field to None.
    return "pronunciation_ipa" in await request.form()


@router.post("/{concept_id}", response_model=GlossaryItemResponse)
def decide_glossary_item(
    http_request: Request,
    application: CurrentApplication,
    book_id: str,
    concept_id: str,
    request: Annotated[GlossaryDecisionRequest, Form()],
    has_ipa: Annotated[bool, Depends(_has_ipa_field)],
) -> GlossaryItemResponse | RedirectResponse:
    """Accept, correct, fix, or skip a single detected term."""
    if not concept_id.strip():
        raise GlossaryNotFoundError(
            f"в глоссарии книги {book_id} нет понятия {concept_id!r}"
        )
    if has_ipa and request.action.value == "skip":
        raise HTTPException(422, "при пропуске термина нельзя указать IPA")
    concept = application.approve_glossary(
        GlossaryDecisionCommand(
            book_id=book_id,
            decision=request.action,
            pronunciation_ipa=(request.pronunciation_ipa or "") if has_ipa else None,
            translation=request.text,
            concept_id=concept_id,
            note=request.note,
            type=request.type,
        )
    )
    if wants_html(http_request):
        return RedirectResponse(
            url=f"/books/{book_id}/glossary", status_code=303
        )
    updated = application.approve_glossary.review(book_id).item_for_concept(concept.id)
    if updated is None:
        raise GlossaryNotFoundError(
            f"решение по понятию {concept_id!r} книги {book_id} не сохранилось"
        )
    return GlossaryItemResponse.of_item(updated)


@router.post("/{concept_id}/note", response_model=GlossaryItemResponse)
def set_glossary_note(
    http_request: Request,
    application: CurrentApplication,
    book_id: str,
    concept_id: str,
    request: Annotated[GlossaryNoteRequest, Form()],
) -> GlossaryItemResponse | RedirectResponse:
    """Update translation guidance for an item without changing the accepted translation."""
    concept = application.approve_glossary.set_note(
        GlossaryNoteCommand(
            book_id=book_id, concept_id=concept_id, note=request.note
        )
    )
    if wants_html(http_request):
        return RedirectResponse(url=f"/books/{book_id}/glossary", status_code=303)
    updated = application.approve_glossary.review(book_id).item_for_concept(concept.id)
    if updated is None:
        raise GlossaryNotFoundError(
            f"указание по понятию {concept_id!r} книги {book_id} не сохранилось"
        )
    return GlossaryItemResponse.of_item(updated)


__all__ = ["router"]
