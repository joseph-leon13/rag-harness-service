"""Which database errors are a passing blip (worth re-running the whole job) and which are not.

Decided by SQLSTATE class, never by message text. Transient:
- `08` connection exceptions, `40` transaction rollback (serialization failure, deadlock),
  `53` insufficient resources (too many connections, out of memory, disk full), `57` operator
  intervention (admin shutdown, cannot connect now, query canceled by a statement timeout),
  `58` system errors (I/O), and `55P03` lock not available;
- an OperationalError with no SQLSTATE: the client lost the connection before the server said why,
  or no pool connection became free in time (psycopg_pool's PoolTimeout is one).

Everything else (integrity, data, syntax, privilege errors, `54` program limits, ...) is permanent:
re-running the same job would fail the same way. Retries are bounded by the caller.
"""

from psycopg import OperationalError

TRANSIENT_SQLSTATE_CLASSES = frozenset({"08", "40", "53", "57", "58"})
TRANSIENT_SQLSTATES = frozenset({"55P03"})


def is_transient_database_error(exc: BaseException) -> bool:
    if not isinstance(exc, OperationalError):
        return False
    sqlstate = exc.sqlstate
    if sqlstate is None:
        return True
    return sqlstate[:2] in TRANSIENT_SQLSTATE_CLASSES or sqlstate in TRANSIENT_SQLSTATES
