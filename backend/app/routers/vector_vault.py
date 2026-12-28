"""REST API for the Shared Reusable AI Vector Vault (`storage/vector_vault/`)."""

from __future__ import annotations

import io

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.services.vector_vault import (
    delete_vault_vector,
    generate_and_save_ai_vector,
    list_vault_vectors,
    render_vault_vector_rgba,
)

router = APIRouter(prefix="/api/vector-vault", tags=["vector_vault"])


class GenerateVectorRequest(BaseModel):
    concept_prompt: str = Field(..., min_length=2, max_length=160)
    category_hint: str = Field(default="idea_insight", max_length=40)


@router.get("")
def get_vector_vault_catalog(category: str | None = Query(default=None)):
    """List all starter + AI-generated reusable vector icons in the Shared Vector Vault."""
    items = list_vault_vectors()
    if category and category.strip() and category.strip().lower() != "all":
        cat_low = category.strip().lower()
        items = [it for it in items if str(it.get("category") or "").lower() == cat_low]
    categories = sorted({str(it.get("category") or "other") for it in list_vault_vectors()})
    return {
        "total": len(items),
        "categories": categories,
        "vectors": items,
    }


@router.get("/{vector_id}/preview.png")
def get_vector_preview_png(
    vector_id: str,
    size: int = Query(default=128, ge=32, le=512),
    primary: str = Query(default="#F59E0B"),
    secondary: str = Query(default="#0EA5E9"),
    accent: str = Query(default="#EC4899"),
    finish: str = Query(default="sticker_diecut"),
):
    """Render a live palette-colored RGBA PNG preview of any vault vector ($0 local)."""
    img = render_vault_vector_rgba(
        vector_id,
        size_px=size,
        primary_hex=primary,
        secondary_hex=secondary,
        accent_hex=accent,
        finish=finish,
    )
    if img is None:
        raise HTTPException(status_code=404, detail=f"Vector '{vector_id}' not found")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@router.post("/generate")
def create_ai_vector(body: GenerateVectorRequest):
    """Generate a brand-new palette-tokenized SVG icon via Gemini Flash (~₹0.01) & save permanently to the vault."""
    try:
        rec = generate_and_save_ai_vector(
            body.concept_prompt,
            category_hint=body.category_hint,
        )
        return {"ok": True, "vector": rec}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"AI vector creation failed: {exc}") from exc


@router.delete("/{vector_id}")
def remove_vault_vector(vector_id: str):
    """Delete a saved vector from the Shared Vector Vault."""
    if not delete_vault_vector(vector_id):
        raise HTTPException(status_code=404, detail=f"Vector '{vector_id}' not found")
    return {"ok": True, "deleted_id": vector_id}
