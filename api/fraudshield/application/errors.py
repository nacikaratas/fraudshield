from __future__ import annotations


class NotFound(Exception):
    pass


class VersionConflict(Exception):
    """Optimistic-lock failure: someone else changed the case since it was read."""


class AlreadyResolved(Exception):
    pass


class NotLeaseHolder(Exception):
    """Another analyst holds the lease on this case."""
