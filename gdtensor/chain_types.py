"""Annotation-only ``Result`` alias for internal modules.

Internal modules cannot import the package ``Result`` alias without an import
cycle. All internal functions use ``from __future__ import annotations``, so
annotations are never evaluated; the real ``Result[T] = Ok[T] | Err[Error]``
alias is defined in the package ``__init__``.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if sys.version_info >= (3, 12):
    from typing import TypeAliasType as TypeAliasType
else:  # Python 3.10 and 3.11
    from typing_extensions import TypeAliasType as TypeAliasType

if TYPE_CHECKING:
    from typing import TypeVar, Union

    from .internal.result import Error
    from .internal.products import Err, Ok

    T = TypeVar("T")
    Result = Union["Ok[T]", "Err[Error]"]
else:  # pragma: no cover - never evaluated at runtime
    Result = object

__all__ = ["Result"]
