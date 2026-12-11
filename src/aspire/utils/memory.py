"""
Memory related utilities.
"""

import logging

import psutil

logger = logging.getLogger(__name__)


def resolve_memory_size_limit(mem_sz_lmt):
    """
    Resolve a memory size limit to an integer number of bytes.

    :param mem_sz_lmt: Non-negative number of bytes, or a
        string percent of total physical memory such as `"25%"`.
    :return: Memory size limit in bytes as `int`.
    """
    if isinstance(mem_sz_lmt, str):
        txt = mem_sz_lmt.strip()
        if not txt.endswith("%"):
            raise ValueError(
                "String `mem_sz_lmt` must be a percent such as '25%',"
                f" found {mem_sz_lmt!r}."
            )
        try:
            pct = float(txt[:-1])
        except ValueError:
            raise ValueError(
                f"Unable to parse percent from `mem_sz_lmt`={mem_sz_lmt!r}."
            ) from None
        if not 0 <= pct <= 100:
            raise ValueError(f"`mem_sz_lmt` percent must be in [0, 100], found {pct}.")
        # psutil reports total physical memory on Linux, macOS and Windows.
        total = psutil.virtual_memory().total
        limit = int(total * pct / 100)
        logger.info(
            f"Memory size limit {mem_sz_lmt} of {total} bytes"
            f" physical memory: {limit} bytes."
        )
        return limit

    limit = int(mem_sz_lmt)
    if limit < 0:
        raise ValueError(f"`mem_sz_lmt` must be non-negative, found {mem_sz_lmt}.")
    return limit
