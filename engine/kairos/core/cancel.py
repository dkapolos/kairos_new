"""Cooperative cancellation of background work.

A durable job's worker raises ``JobCancelled`` from its progress callback once
it no longer owns the job's lease. Code that calls such a callback must let it
propagate: swallowing it would let a stale worker keep running analyses beside
the replacement worker.
"""


class JobCancelled(Exception):
    """The caller must stop work immediately; do not catch and continue."""
