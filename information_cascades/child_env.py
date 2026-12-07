# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Builds the environment of the child process that runs the outside lab's code.

It passes on a short allowlist of variables, so the child is not handed your API key or tokens.
This guards against accidents, such as that code logging its environment. It is not a sandbox: the
code runs as you, and could read your files, use the network, or find the key in the parent process.
"""

import os

# What the child is given of your own environment: where programs and Python modules are found, the
# locale, and the temporary folder
KEEP = ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "LANG", "LC_ALL", "TMPDIR")
# Variables that say where a tool keeps its credentials or settings, and the name each gets inside
# the empty home
POINTED_INTO_THE_EMPTY_HOME = {
    "CLOUDSDK_CONFIG": "gcloud",
    "BOTO_CONFIG": "boto",
    "GOOGLE_APPLICATION_CREDENTIALS": "google-application-credentials.json",
    "AWS_SHARED_CREDENTIALS_FILE": "aws-credentials",
    "AWS_CONFIG_FILE": "aws-config",
    "NETRC": "netrc",
    "KUBECONFIG": "kubeconfig",
    "DOCKER_CONFIG": "docker",
    "XDG_CONFIG_HOME": "xdg-config",
    "XDG_CACHE_HOME": "xdg-cache",
    "XDG_DATA_HOME": "xdg-data",
}


def bare(empty_home, their_code) -> dict:
    """The child's whole environment. empty_home becomes HOME; it must be new or empty, and is the
    one thing made on disk. their_code is the lab's checked folder, passed on as FS_THEIR_CODE. It
    and PYTHONPATH are made absolute, so the child can start in another folder."""
    home = os.path.abspath(empty_home)
    os.makedirs(home, mode=0o700, exist_ok=True)
    if os.listdir(home):
        raise SystemExit(
            f"{home} must be empty to serve as a child process's HOME. Pass bare() a new folder."
        )
    env = {k: os.environ[k] for k in KEEP if k in os.environ}
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p
        )
    env["HOME"] = home
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name, inside in POINTED_INTO_THE_EMPTY_HOME.items():
        env[name] = os.path.join(home, inside)
    env["FS_THEIR_CODE"] = os.path.abspath(their_code)
    return env
