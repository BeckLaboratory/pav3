"""General utility functions."""

__all__ = [
    'as_bool',
    'collapse_to_set',
    'init_logger',
    'name_list',
    'require_optional_module',
]

import importlib
import logging
from types import ModuleType
from typing import (
    Any,
    Callable,
    Iterable,
    Optional,
)

import agglovar


_optional_modules: dict[str, tuple[Optional[ModuleType], str, Optional[Exception]]] = {
    'matplotlib': (None, 'fig', None),
    'matplotlib.pyplot': (None, 'fig', None),
    'blablabla2': (None, 'bla', None),
}


def require_optional_module(
        mod_name: str,
) -> ModuleType:
    """Load an optional module.

    :param mod_name: Name of the module to load. Can be an alias (e.g. "mpl" for "matplotlib").

    :returns: The loaded module.

    :raises ModuleNotFoundError: If the module is not found.
    :raises ValueError: If the module name is not a known optional module.
    """
    try:
        module_obj, group, import_ex = _optional_modules[mod_name]
    except KeyError as e:
        raise ValueError(f'Unknown optional module "{mod_name}"') from e

    if module_obj is not None:
        return module_obj

    if import_ex is None:
        try:
            module_obj = importlib.import_module(mod_name)
            _optional_modules[mod_name] = (module_obj, group, import_ex)
            return module_obj

        except ImportError as e:
            import_ex = e
            _optional_modules[mod_name] = (module_obj, group, import_ex)

    raise ModuleNotFoundError(
        f'Optional module "{mod_name}" is missing: '
        f'Install the optional dependency group, e.g. "pip install pav3[{group}]": '
        f'{import_ex}'
    ) from import_ex


def as_bool(
        val: Any,
        fail_to_none: bool = False
) -> Optional[bool]:
    """Get a boolean value.

    True values: "true", "1", "yes", "t", "y", True, 1
    False values: "false", "0", "no", "f", "n", False, 0

    String values are case-insensitive.

    :param val: Value to interpret.
    :param fail_to_none: If `True`, return `None` if `val` is not a recognized boolean value (see above).

    :returns: Boolean value representing `val`.

    :raises ValueError: If `val` is not a recognized boolean value and `fail_to_none` is `False`.
    """
    if issubclass(val.__class__, bool):
        return val

    val = str(val).lower()

    if val in {'true', '1', 'yes', 't', 'y'}:
        return True

    if val in {'false', '0', 'no', 'f', 'n'}:
        return False

    if fail_to_none:
        return None

    raise ValueError('Cannot interpret as boolean value: {}'.format(val))


def name_list(
        names: Iterable[str],
        n: int = 3,
) -> str:
    """Quote the first names of a list for a message, adding "..." if there are more.

    :param names: Names in order.
    :param n: Number of names to show.

    :returns: Names (e.g. '"chrA", "chrB", "chrC", ...').
    """
    names = list(names)

    return ', '.join(f'"{name}"' for name in names[:n]) + (', ...' if len(names) > n else '')


def collapse_to_set(
        to_flatten: Iterable[Any],
        to_type: Optional[Callable] = None
) -> set[Any]:
    """Flatten an iterable and collapse into a set.

    For each element in the iterable, if it is not a tuple or list, `to_type` is applied (if defined) and the element
    is added to the set. Tuple or list elements are recursively unpacked.

    :param to_flatten: Iterable to flatten.
    :param to_type: A function to convert each element to a specific type (e.g. "int" or "float").

    :returns: Set of unique elements.

    :raises ValueError: If a value fails validation through `to_type`.
    """
    to_flatten = list(to_flatten)  # Copy so the original list is not modified
    s = set()

    if to_type is None:
        to_type = _ident

    while len(to_flatten) > 0:
        v = to_flatten.pop()

        if isinstance(v, (tuple, list)):
            to_flatten.extend(v)
        else:
            s.add(to_type(v))

    return s


def _ident(x):
    """Parameter identity function."""
    return x


def init_logger(
        level: Optional[int | str] = logging.INFO,
        console_format: str = '[%(asctime)s]: %(levelname)s (%(name)s): %(message)s',
        force: bool = False,
) -> None:
    """Initialize the PAV root logger.

    :param level: Logging level by name or integer.
    :console_format: Format for console logger.
    :force: If the PAV root logger already has a handler, then stop. Otherwise, clear handlers.
    """

    root_logger = logging.getLogger(__name__.split('.')[0])
    root_logger_agg = logging.getLogger(agglovar.__name__)

    if root_logger.handlers:
        if not force:
            return

        for handler in root_logger.handlers:
            root_logger.removeHandler(handler)

    if level is None:
        level = logging.INFO

    root_logger.setLevel(level)
    root_logger_agg.setLevel(level)

    # Add console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter(
            console_format,
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    )

    root_logger.addHandler(console_handler)
    root_logger_agg.addHandler(console_handler)
