import logging
import re

from alembic.autogenerate import produce_migrations
from alembic.migration import MigrationContext
from alembic.operations import Operations, ops
from sqlalchemy import CheckConstraint, Enum, MetaData, Sequence, String, inspect
from sqlalchemy.engine import Connection
from sqlalchemy.sql import ClauseElement, visitors
from sqlalchemy.sql.functions import next_value


logger = logging.getLogger(__name__)


def _normalize_sql(sql: str) -> str:
    # Ignore formatting outside literals and quoted identifiers.
    tokens = re.findall(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|[\w$]+|\S", sql)
    return " ".join(tokens)


def _compare_server_default(
    _context, inspected_column, _model_column, inspected_default, model_default, rendered_default
):
    if inspected_default is None or rendered_default is None:
        return inspected_default != rendered_default
    # PostgreSQL adds this cast when reflecting sequence-backed defaults.
    inspected_default = re.sub(
        r"^(nextval\('(?:''|[^'])*')::regclass\)$", r"\1)", inspected_default
    )
    if isinstance(inspected_column.type, String) and not isinstance(inspected_column.type, Enum):
        if isinstance(getattr(model_default, "arg", None), str):
            rendered_default = "'" + rendered_default.replace("'", "''") + "'"
        inspected_default = re.sub(
            r"^('(?:''|[^'])*')::(?:character varying|text)$", r"\1", inspected_default
        )
        rendered_default = re.sub(
            r"^('(?:''|[^'])*')::(?:character varying|text)$", r"\1", rendered_default
        )
    return _normalize_sql(inspected_default) != _normalize_sql(rendered_default)


def _compare_type(_context, _inspected_column, _model_column, inspected_type, model_type):
    # Alembic's default comparison can miss bounded-to-unbounded string changes.
    if isinstance(inspected_type, String) and isinstance(model_type, String):
        if not isinstance(model_type, Enum) and inspected_type.length != model_type.length:
            return True
    return None


def _native_enum(column, dialect):
    column_type = column.type.dialect_impl(dialect)
    while hasattr(column_type, "item_type"):
        column_type = column_type.item_type.dialect_impl(dialect)
    if isinstance(column_type, Enum) and column_type.native_enum:
        return column_type
    return None


def _existing_table_issues(table, inspector, connection):
    schema = table.schema
    primary_key = inspector.get_pk_constraint(table.name, schema=schema)["constrained_columns"]
    if tuple(primary_key) != tuple(column.name for column in table.primary_key.columns):
        yield f"{table.fullname}: primary key differs"

    checks = {
        check["name"]: _normalize_sql(check["sqltext"])
        for check in inspector.get_check_constraints(table.name, schema=schema)
    }
    for constraint in table.constraints:
        if not isinstance(constraint, CheckConstraint):
            continue
        expression = _normalize_sql(str(constraint.sqltext.compile(
            dialect=connection.dialect, compile_kwargs={"literal_binds": True}
        )))
        name = constraint.name
        if name is None:
            name = next((name for name, sql in checks.items() if sql == expression), None)
        if checks.pop(name, None) != expression:
            yield f"{table.fullname}: check constraint {constraint.name or expression} differs"
    for name in sorted(checks):
        yield f"{table.fullname}: check constraint {name} is absent from the model"

    reflected_columns = {
        column["name"]: column for column in inspector.get_columns(table.name, schema=schema)
    }
    for column in table.columns:
        computed = reflected_columns.get(column.name, {}).get("computed")
        if computed and column.computed is not None:
            expression = str(column.computed.sqltext.compile(
                dialect=connection.dialect, compile_kwargs={"literal_binds": True}
            ))
            stored = column.computed.persisted
            if _normalize_sql(expression) != _normalize_sql(computed["sqltext"]) or (
                stored is not None and stored != computed["persisted"]
            ):
                yield f"{table.fullname}.{column.name}: generated column expression or storage differs"
        elif column.name in reflected_columns and (computed is not None or column.computed is not None):
            yield f"{table.fullname}.{column.name}: generated column definition differs"

        for default in (column.default, column.onupdate, column.server_default):
            sequences = [default] if isinstance(default, Sequence) else []
            argument = getattr(default, "arg", None)
            if isinstance(argument, ClauseElement):
                sequences.extend(
                    node.sequence for node in visitors.iterate(argument)
                    if isinstance(node, next_value)
                )
            for sequence in sequences:
                if not inspector.has_sequence(sequence.name, schema=sequence.schema):
                    yield f"{table.fullname}.{column.name}: sequence {sequence.name} is missing"


def _automatic_column(operation):
    column = operation.column
    return (
        column.nullable
        and column.server_default is None
        and column.server_onupdate is None
        and not isinstance(column.default, Sequence)
        and not column.primary_key
        and not column.unique
        and not column.index
        and not column.foreign_keys
        and not column.constraints
    )


def _describe(operation):
    label = type(operation).__name__.removesuffix("Op")
    table = ".".join(part for part in (
        getattr(operation, "schema", None), getattr(operation, "table_name", None)
    ) if part)
    if not table:
        return label
    name = next((
        value for attr in ("column_name", "index_name", "constraint_name")
        if (value := getattr(operation, attr, None))
    ), None)
    if isinstance(operation, ops.AddColumnOp):
        return f"{table}.{operation.column.name}: add column requires a plain nullable column"
    return f"{table}{'.' + name if name else ''}: {label}"


def apply_model_additions(connection: Connection, metadata: MetaData) -> None:
    modeled_schemas = {table.schema for table in metadata.tables.values()}

    def include_name(name, kind, _parent_names):
        return kind != "schema" or name is None or name in modeled_schemas

    migration_context = MigrationContext.configure(connection, opts={
        "compare_server_default": _compare_server_default,
        "compare_type": _compare_type,
        "include_schemas": True,
        "include_name": include_name,
    })
    changes = produce_migrations(migration_context, metadata).upgrade_ops.ops
    new_tables = {
        (change.schema, change.table_name)
        for change in changes if isinstance(change, ops.CreateTableOp)
    }
    inspector = inspect(connection)
    enums = inspector.get_enums(schema="*")
    enum_labels = {(entry["schema"], entry["name"]): entry["labels"] for entry in enums}
    enum_labels.update({(None, entry["name"]): entry["labels"] for entry in enums if entry["visible"]})

    issues = set()
    columns_to_add = []
    for change in changes:
        if isinstance(change, ops.CreateTableOp):
            continue
        if not isinstance(change, ops.ModifyTableOps):
            issues.add(_describe(change))
            continue
        for operation in change.ops:
            if (
                (change.schema, change.table_name) in new_tables
                and isinstance(operation, ops.CreateIndexOp)
            ):
                continue  # create_all() also creates indexes on the new tables
            if not isinstance(operation, ops.AddColumnOp) or not _automatic_column(operation):
                issues.add(_describe(operation))
                continue
            enum = _native_enum(operation.column, connection.dialect)
            if enum is not None and (enum.schema, enum.name) not in enum_labels:
                issues.add(f"{change.table_name}.{operation.column.name}: PostgreSQL enum {enum.name} is missing")
                continue
            columns_to_add.append(operation)

    for table in metadata.tables.values():
        if (table.schema, table.name) not in new_tables:
            issues.update(_existing_table_issues(table, inspector, connection))
        for column in table.columns:
            enum = _native_enum(column, connection.dialect)
            if enum is None:
                continue
            labels = enum_labels.get((enum.schema, enum.name))
            if labels is not None and labels != enum.enums:
                issues.add(f"{table.fullname}.{column.name}: PostgreSQL enum {enum.name} labels differ")

    if issues:
        details = "\n".join(f"- {issue}" for issue in sorted(issues))
        raise RuntimeError(f"Schema changes require an explicit Alembic migration:\n{details}")

    operations = Operations(migration_context)
    for operation in columns_to_add:
        operations.invoke(operation)
    tables_to_create = [table for table in metadata.tables.values() if (table.schema, table.name) in new_tables]
    if tables_to_create:
        metadata.create_all(connection, tables=tables_to_create)
    if tables_to_create or columns_to_add:
        logger.info("Added %d model table(s) and %d model column(s)", len(tables_to_create), len(columns_to_add))
