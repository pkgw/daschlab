# Copyright the President and Fellows of Harvard College
# Licensed under the MIT License

"""
Utilities for dealing with tables.
"""

from copy import deepcopy

__all__ = [
    "dasch_try_filled",
]

def dasch_try_filled(container, fillval):
    """
    Call `.filled()` on an object if possible. If not, return a copy

    There are places where we want to call .filled() on an Astropy table column
    if it is masked, but we're not sure if it is actually masked or not. This
    helper lets us be agnostic about which we're dealing with. In the no-op
    case, we return a deep copy to have semantics that are consistent with the
    "filled" case.
    """
    if hasattr(container, "filled"):
        return container.filled(fillval)

    return deepcopy(container)
