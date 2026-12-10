#!/usr/bin/env python3
# Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
# Author: Muhammad Faudzan Abdullah
# SPDX-License-Identifier: Apache-2.0

"""
Add to <name>.h a function that runs the model with its own weights.

The function the compiler generates takes every weight array as a parameter,
so each caller has to pass them all, in order, with a cast for each because
the arrays are const. <name>_infer() does that once: it takes only what is
not a weight, the input and the output, and fills in the rest from
<name>_weights.h.

A parameter is a weight when the weights header declares an array with the
same name behind the prefix, the same element type and the same shape. The
importers name the parameters after the arrays for that reason.

Usage:
    python3 infer_header.py out/har.h out/har_weights.h --prefix har
"""

import argparse
import os
import re

PARAM = re.compile(r"(.+?)\s*\b([A-Za-z_]\w*)((?:\[\d+\])*)")
PROTOTYPE = re.compile(r"^int32_t (\w+)\((.*?)\);", re.S | re.M)
WEIGHT = re.compile(r"extern const\s+(\w+)\s+(\w+)((?:\[\d+\])+);")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("header", help="the <name>.h the compiler wrote")
    ap.add_argument("weights", help="the <name>_weights.h of the same model")
    ap.add_argument("--prefix", required=True, help="prefix of the weight arrays")
    args = ap.parse_args()

    text = open(args.header).read()
    found = PROTOTYPE.findall(text)
    if len(found) != 1:
        print(f"{args.header}: expected one function, found {len(found)}; left as it is")
        return 0
    function, body = found[0]
    if f"{function}_infer(" in text:
        return 0

    weights = {name: (ctype, dims)
               for ctype, name, dims in WEIGHT.findall(open(args.weights).read())}

    own, call = [], []
    bound = 0
    for param in (p.strip() for p in body.split(",")):
        ctype, name, dims = PARAM.fullmatch(param).groups()
        array = f"{args.prefix}_{name}"
        if weights.get(array) == (ctype, dims):
            # an array of arrays goes in as a pointer to its first row
            rows = re.findall(r"\[\d+\]", dims)[1:]
            cast = f"{ctype} (*){''.join(rows)}" if rows else f"{ctype} *"
            call.append(f"({cast}){array}")
            bound += 1
        else:
            own.append(param)
            call.append(name)
    if bound == 0:
        print(f"{args.header}: no parameter matches an array in "
              f"{os.path.basename(args.weights)}; left as it is")
        return 0

    head = f"static inline int32_t {function}_infer("
    call_head = f"    return {function}("
    wrapper = f'''
#include "{os.path.basename(args.weights)}"

/* The same with the weights of this model filled in, so that a caller passes
   only what changes from one run to the next. The weight arrays are const,
   and the function above takes plain arrays since it cannot know which of
   its arguments are only read; hence the casts. */
{head}{(",\n" + " " * len(head)).join(own)})
{{
{call_head}{(",\n" + " " * len(call_head)).join(call)});
}}
'''
    end = text.rindex("\n#endif")
    with open(args.header, "w") as f:
        f.write(text[:end] + wrapper + text[end:])
    names = ", ".join(PARAM.fullmatch(p).group(2) for p in own)
    print(f"added {function}_infer({names}) to {args.header}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
