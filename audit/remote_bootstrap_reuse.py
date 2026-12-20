"""Strict execution policy, separate from the byte-pinned environment recipe."""
from . import remote_bootstrap


def script(plan):
    recipe, source = remote_bootstrap._recipe()
    if recipe != plan:
        raise ValueError("bootstrap recipe changed")
    # Keep the original marker, interpreter and runtime checks. Even if the
    # directory disappears after the precheck there is no installer entry point.
    return source.decode("utf-8") + """
def _forbidden(*args, **kwargs):
    raise SystemExit("existing environment required")

_install = _download_uv = _forbidden
def reuse_only(data):
    root = Path.cwd() / '.wdv3-env' / data['recipe_sha256']
    if root.parent.is_symlink() or root.is_symlink() or not root.is_dir():
        _forbidden()
    main(data)
""" + f"\nreuse_only({recipe!r})\n"
