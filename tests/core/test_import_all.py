# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import importlib
import pkgutil

import pytest

import sorbetto

# The names of all modules of sorbetto, found by exploring its directories. In this
# way, new modules are tested without having to modify this file.
MODULE_NAMES = ["sorbetto"] + [
    module.name for module in pkgutil.walk_packages(sorbetto.__path__, "sorbetto.")
]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_import_all(module_name):
    """
    Tests that a module of sorbetto can be imported, as well as all its public names.

    There is no `import` statement for the tested module, because its name is only
    known at runtime, as a string. The import is done by `importlib.import_module`.

    Args:
        module_name (str): the full name of the module, e.g. "sorbetto.tile".
    """
    print(f"import {module_name}")
    # THE IMPORT IS HERE. This is equivalent to the statement `import <module_name>`.
    module = importlib.import_module(module_name)
    # Everything that is declared as public must exist. As the module is now imported,
    # `getattr` is equivalent to the statement `from <module_name> import <name>`.
    for name in getattr(module, "__all__", []):
        print(f"from {module_name} import {name}")
        getattr(module, name)
