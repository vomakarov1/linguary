"""Optional user-approved IPA transcription on glossary term concepts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from alembic import op
import sqlalchemy as sa

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable `pronunciation_ipa` column to `term_concepts`."""
    op.add_column("term_concepts", sa.Column("pronunciation_ipa", sa.String(), nullable=True))


def downgrade() -> None:
    """Drop `pronunciation_ipa` from `term_concepts` without losing approved values."""
    connection = op.get_bind()
    if connection.execute(
        sa.text(
            "SELECT EXISTS (SELECT 1 FROM term_concepts WHERE pronunciation_ipa IS NOT NULL)"
        )
    ).scalar_one():
        raise RuntimeError("нельзя удалить утверждённые транскрипции глоссария")
    if (
        connection.dialect.name == "sqlite"
        and cast(tuple[int, ...], connection.dialect.server_version_info) < (3, 35, 0)
    ):
        raise RuntimeError("для безопасного отката транскрипций глоссария нужен SQLite 3.35 или новее")
    # Direct DROP COLUMN avoids SQLite batch table recreation cascading deletes to term_variants.
    op.drop_column("term_concepts", "pronunciation_ipa")
