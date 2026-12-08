"""Retry file reads and writes that a network share refuses for a moment.

SMB/CIFS shares answer some opens with a transient error instead of data: ``EAGAIN``
when too many opens are in flight (the client is out of credits), ``EBUSY`` when the
server reports a sharing violation from another process on the NAS. The same file reads
fine a moment later, so failing the whole import on the first refusal is wrong
(RC2 raw TIFs on ``/backup1``, a Synology over SMB 3.1.1, 2026-11-05).

Writes see the same refusals: RC1 BuildTilePyramids on a CIFS mount of storage2 failed 54 tiles of
one level with EAGAIN while saving them (2026-12-07); the same section built cleanly when rerun.
The next run of that section failed with ``ECONNABORTED`` (errno 103, "Software caused connection
abort"): the CIFS client drops and re-establishes its session, so ``ECONNABORTED`` and
``ECONNRESET`` are retried too.
"""
from __future__ import annotations

import errno
import logging
import os
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar('T')

#: errno values that mean "try again", not "this file is broken".
TRANSIENT_ERRNOS = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EBUSY, errno.ECONNABORTED, errno.ECONNRESET})

#: Writes retry transient share errors this many times in all, waiting WRITE_BASE_DELAY seconds before the
#: first retry and doubling: 0.5 + 1 + ... + 32 = 63.5 s at most. A write that succeeds waits nothing. 15.5 s
#: (6 attempts) was too short for storage2 under load (RC1_Crush sections 4, 6 and 54, 2026-12-08).
WRITE_ATTEMPTS = 8
WRITE_BASE_DELAY = 0.5

_logger = logging.getLogger(__name__)


def is_transient(error: BaseException) -> bool:
    """True for an OSError a share raises when it will likely succeed on a retry."""
    return isinstance(error, OSError) and getattr(error, 'errno', None) in TRANSIENT_ERRNOS


def call_with_io_retry(read: Callable[[], T], attempts: int, base_delay: float, description: str = '',
                       sleep: Callable[[float], None] = time.sleep, log_retries: bool = True) -> T:
    """Call ``read``, retrying transient share errors with doubling delays.

    :param read: the read to attempt; called with no arguments.
    :param attempts: total calls, the first included.
    :param base_delay: seconds before the first retry; each later wait doubles.
    :param description: what is being read, for the retry log line.
    :param sleep: injectable for tests.
    :param log_retries: log a warning before each retry.
    :raises OSError: the last transient error after ``attempts`` tries, or any other error at once.
    """
    for attempt in range(attempts):
        try:
            return read()
        except OSError as error:
            if not is_transient(error) or attempt == attempts - 1:
                raise
            delay = base_delay * (2 ** attempt)
            if log_retries:
                _logger.warning('Transient I/O error on %s (%s); retry %d/%d in %.2f s',
                                description, error, attempt + 1, attempts - 1, delay)
            sleep(delay)
    raise AssertionError('unreachable: the loop returns or raises')


def write_with_io_retry(path: str, write: Callable[[str], None], attempts: int = WRITE_ATTEMPTS,
                       base_delay: float = WRITE_BASE_DELAY, sleep: Callable[[float], None] = time.sleep) -> None:
    """Call ``write(path)``, retrying transient share errors (:func:`call_with_io_retry`).

    *write* must write the whole file, overwriting it. A failed attempt deletes the partial *path*, so the last
    failure leaves no file; other errors, and the last transient one, propagate.

    The file is written in place, not to a temporary name and renamed: on a local disk the rename made
    BuildTilePyramids 70-90% slower (2026-12-07), and ``nornir_shared.files.copy_file`` measured about 40% on a
    network share. A killed process can still leave a truncated file.
    """

    def attempt() -> None:
        try:
            write(path)
        except BaseException:
            try:
                os.remove(path)
            except OSError:
                pass
            raise

    call_with_io_retry(attempt, attempts=attempts, base_delay=base_delay, description=f'write of {path}',
                       sleep=sleep)
