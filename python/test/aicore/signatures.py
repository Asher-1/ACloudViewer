# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Shared public signature assertions; task adaptations live with each task."""

import ast


def check(function, keywords, positional=0):
    line = function.__doc__.splitlines()[0].replace('IntVector[]', '[]')
    args = ast.parse('def ' + line + ':\n    pass\n').body[0].args
    parameters = [
        a.arg for a in args.posonlyargs + args.args if a.arg != 'self'
    ]
    required = set(parameters[:len(parameters) - len(args.defaults)])
    required.update(a.arg
                    for a, default in zip(args.kwonlyargs, args.kw_defaults)
                    if default is None)
    names = set(parameters) | {a.arg for a in args.kwonlyargs}
    supplied = set(keywords)
    assert not supplied - set(names), (line, 'unknown', supplied - set(names))
    assert not supplied.intersection(
        parameters[:positional]), (line, 'duplicate positional argument')
    assert not required - supplied - set(parameters[:positional]), (
        line, 'missing', required - supplied - set(parameters[:positional]))


def check_recipe_signature(ai, recipe, paths=None, call=None, positional=1):
    cls = getattr(ai, recipe["session"])
    paths = dict(recipe["models"]) if paths is None else paths
    options = recipe.get("options", {})
    assert not set(paths).intersection(options)
    check(cls.__init__, {**paths, **options, "device": "cpu"})
    call = dict(recipe.get("call", {})) if call is None else call
    for name in ("relative_box", "relative_boxes"):
        if name in call:
            call["boxes"] = call.pop(name)
    check(getattr(cls, recipe["method"]), call, positional)
