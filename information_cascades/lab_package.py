# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Finds the outside lab's code, which is not in this repository, and refuses its folder unless
every file in it that Python could import belongs to the pinned package.

The check shows that you run the same bytes we ran. It is not a review of what those bytes do, and
they run with your permissions: see child_env.py.
"""

import hashlib
import os
import sys

# sha256 of every .py file in the code/ folder of the pinned package. The folder holds nothing else.
PINNED_SHA256 = {
    "_metrics.py": "1eb9946da610bd542e37be3ee7d782d1aac08b5d7a93ff7d179361baf7877374",
    "analyze_grader_final_five_information.py": "fded75f178fe4b8ff2655215fedb06de18fe5b5a2485a5ec9608b2eb2fc82b93",
    "analyze_grader_final_five_pay.py": "84e09ece6f0da9408273b641130e59bc3b7f5ea1489ac0d455a522cc74630013",
    "analyze_grader_outcomes.py": "9d3f06a62da65a06c30e04adff7b4fe6f871ecc698d0e47deb6f2995c333ddb4",
    "analyze_grader_verbatim_expansion.py": "45b9547e7aebb2de106e2812a3b9019191c4be7b6e7944e375a2311be331327a",
    "arms.py": "d4aef4d21ab07601c0895b29b1ab2d399474f5327d827f925d00f36380908ef9",
    "check_records.py": "f3467270ad88f6d437b58b1d4f79fffce67cacd62e22245c530e928a659f5253",
    "extract_blog_examples.py": "1b9558502f1301dbe56ff53701d383a1b3a495680fdff4353131dee1e2873964",
    "fs_footer.py": "a59e5ed9fe2b48db29eb20d6d9d5056dfb00c0f792431d7d0c85d66f3f64c43e",
    "make_board_rule_outcomes.py": "2ccf18fecaec2aca5e61dc31b159aac08d4362ecddad65c42da2f91df82a4c33",
    "make_grader_beliefs_by_position.py": "dc05ca52d4fbc5ff0facf211719ea12552dc23f71b552acb870058caa77da005",
    "make_grader_beliefs_by_position_information.py": "8ff0044edaa1c9509039e2a231234aabd33ac54c4b2f2d296ecc46621522ab30",
    "make_prompt_comparison.py": "70070679ed50acef6720eca3c6d7313763a800edef33269ae41d976685efa4ec",
    "master.py": "91f6e260c53a0f6fdf439cd8dc9f089b4fcf898085105afcdf7d62506419e687",
    "scenarios.py": "51e19ea34d4539be8e6ae9cec48aead3fc7450ea52ffe95fe36146f8a1f3a750",
}
NEEDED = ("scenarios.py", "arms.py")  # the two files of the lab's that lab_worker.py imports
# What Python can import, or runs when it starts or imports: source, compiled files, extension
# modules, path files
IMPORTABLE = (".py", ".pyw", ".pyc", ".pyo", ".pyd", ".so", ".pth")
HOW_TO_MEND = (
    "Unpack the outside lab's package again into an empty folder (the README at the repository's "
    "root gives its address and the commit). Nothing was imported from that folder."
)


def code_dir():
    """The folder named by FS_THEIR_CODE, after checking it. Stops with a plain message, before
    anything is imported from the folder, if it is not set, lacks scenarios.py or arms.py, or holds,
    at any depth, anything Python could import that is not a file of the pinned package with the
    pinned sha256. Other files (notes, data) may be there. Also tells Python not to write compiled
    files, so that importing from the folder does not itself leave a __pycache__ there."""
    folder = os.environ.get("FS_THEIR_CODE", "")
    if not folder or not os.path.isfile(os.path.join(folder, "scenarios.py")):
        raise SystemExit(
            "FS_THEIR_CODE is not set, or its folder has no scenarios.py. Unpack the outside lab's "
            "package (the README at the repository's root gives its address and the commit) and "
            "set FS_THEIR_CODE to its code/ folder."
        )
    for name in NEEDED:
        if not os.path.isfile(os.path.join(folder, name)):
            raise SystemExit(
                f"{name} is missing from {folder}, the folder FS_THEIR_CODE names. {HOW_TO_MEND}"
            )
    # The whole folder is checked, not only NEEDED: it goes first on the import path, so a stray
    # file named like a library would run in its place.
    for where, folders, files in os.walk(folder):
        for name in folders:
            # The walk does not look inside a linked folder, so what Python could import from it
            # would go unchecked.
            if os.path.islink(os.path.join(where, name)):
                raise SystemExit(
                    f"{os.path.join(where, name)} is a link to a folder, which this check cannot "
                    f"look inside, and Python could import from it. {HOW_TO_MEND}"
                )
        if "__pycache__" in folders:
            raise SystemExit(
                f"{os.path.join(where, '__pycache__')} is a folder of compiled files, and a stale "
                "one can be run in place of a checked .py file. Delete that folder and run this "
                "again. Nothing was imported from the folder FS_THEIR_CODE names."
            )
        for name in files:
            if not name.lower().endswith(IMPORTABLE):
                continue
            path = os.path.join(where, name)
            if where != folder or name not in PINNED_SHA256:
                raise SystemExit(
                    f"{path} is a file Python could import, and the pinned package has no such "
                    f"file in its code/ folder. {HOW_TO_MEND}"
                )
            with open(path, "rb") as f:
                found = hashlib.sha256(f.read()).hexdigest()
            if found != PINNED_SHA256[name]:
                raise SystemExit(
                    f"{path} is not the {name} of the pinned package: its sha256 is {found}, and "
                    f"{PINNED_SHA256[name]} was expected. {HOW_TO_MEND}"
                )
    sys.dont_write_bytecode = True
    return folder
