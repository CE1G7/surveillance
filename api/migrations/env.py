from alembic import context
from sqlalchemy import create_engine, pool, text

from app.config import database_url
from app.models import Base, EncryptedString
from app.schema_sync import apply_model_additions


def render_item(kind, item, autogen_context):
    if kind == "type" and isinstance(item, EncryptedString):
        return "sa.Text()"
    return False


def run_migrations() -> None:
    if context.is_offline_mode():
        context.configure(url=database_url(), target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        # All online Alembic invocations for this app use the same lock.
        # Closing this unpooled session releases it, including on failure.
        connection.execute(text("SELECT pg_advisory_lock(1937075308, 1)"))
        connection.commit()
        context.configure(
            connection=connection,
            target_metadata=Base.metadata,
            render_item=render_item,
        )
        with context.begin_transaction():
            context.run_migrations()
        if context.config.attributes.get("apply_model_additions"):
            with connection.begin():
                apply_model_additions(connection, Base.metadata)


run_migrations()
