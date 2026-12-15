"""Preflight and publish individual result files without an inference store."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from .caption_files import caption_document, combine_captions, file_lock, parse_caption


MODES = ("error", "skip", "overwrite")
TXT_MODES = ("error", "skip", "append", "overwrite")


def save_settings(settings=None, *, overwrite=False, txt=True, json=True):
    legacy = "overwrite" if settings is None and overwrite else "error"
    values = dict(txt_mode=legacy, json_mode=legacy, package_mode=legacy, save_package=False,
                  include_crops=False, include_preview=False, directory_override="", tag_separator=", ")
    if settings is not None:
        if not isinstance(settings, dict) or set(settings) - values.keys() - {'coordinate_profiles'}:
            raise ValueError("Unknown result save settings")
        values.update(settings)
        if 'coordinate_profiles' in values:
            from .coordinates import profiles
            values['coordinate_profiles'] = profiles(values['coordinate_profiles'])
    for key in ("save_package", "include_crops", "include_preview"):
        if type(values[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key, enabled in (("txt_mode", txt), ("json_mode", json), ("package_mode", values["save_package"])):
        if values[key] not in (TXT_MODES if key == "txt_mode" else MODES):
            raise ValueError(f"Invalid {key}")
        if overwrite and enabled and values[key] != "overwrite":
            raise ValueError(f"overwrite=true conflicts with {key}")
    if not isinstance(values["directory_override"], str) or not isinstance(values["tag_separator"], str):
        raise ValueError("Expected text for directory_override and tag_separator")
    if values["txt_mode"] == "append" and not values["tag_separator"].strip() and "\n" not in values["tag_separator"]:
        raise ValueError("append requires an unambiguous tag_separator")
    return values


def _append(original, incoming, separator):
    config = dict(escaped_parentheses=True)
    if separator.strip() != "," and "\n" not in separator:
        config.update(input_format="literal_separator", input_separator=separator)
    existing = caption_document(original, read_config=config)
    new = caption_document(incoming, read_config=config, provenance="predictions")
    added = combine_captions(existing, new)["tags"][len(existing["tags"]):]
    if not added:
        return original
    # Keep user spelling, underscores, BOM and line breaks intact.
    rendered = {}
    text = incoming.decode("utf-8-sig")
    tokens = text.split(separator) if "input_format" in config else text.replace("\r", "\n").replace("\n", ",").split(",")
    for token in tokens:
        if token.strip():
            key, = parse_caption(token, **config)
            rendered.setdefault(key, token.strip())
    suffix = separator.join(rendered[name] for name in added)
    tail = original.decode("utf-8-sig")
    separated = (tail.endswith(separator) if "input_format" in config
                 else tail.rstrip(" \t").endswith((",", "\n", "\r")))
    prefix = separator if existing["tags"] and not separated else ""
    return original + (prefix + suffix).encode("utf-8")


def _previous(root, path):
    if not path.is_relative_to(root) or path.resolve() != path or path.is_symlink():
        raise ValueError(f"Unsafe result path: {path}")
    if path.exists() and not path.is_file():
        raise FileExistsError(f"Not a regular result file: {path}")
    return path.read_bytes() if path.exists() else None


def _digest(data):
    return None if data is None else sha256(data).hexdigest()


@dataclass(frozen=True)
class FilePlan:
    root: Path
    path: Path
    mode: str
    previous: str | None
    separator: str

    @property
    def skip(self):
        return self.mode == "skip" and self.previous is not None

    def write(self, data: bytes):
        if self.skip:
            return "skipped"
        locks = SimpleNamespace(root=Path(tempfile.gettempdir()) / "wdv3-result-writes")
        with file_lock(locks, self.path):
            original = _previous(self.root, self.path)
            if _digest(original) != self.previous:
                raise FileExistsError(f"Result changed after preflight: {self.path}")
            if self.mode == "append":
                data = _append(original or b"", data, self.separator)
            if original == data:
                return "unchanged"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.path.parent, prefix=".wdv3-write-") as tmp:
                staged = Path(tmp) / "data"
                with staged.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                if _digest(_previous(self.root, self.path)) != self.previous:
                    raise FileExistsError(f"Result changed during write: {self.path}")
                if original is not None:
                    os.replace(staged, self.path)
                elif os.name == "nt":
                    staged.rename(self.path)
                else:
                    os.link(staged, self.path)
            return "written"


def plan_files(root, base, settings, *, txt, json):
    plans = {}
    for kind, enabled, suffix in (("txt", txt, ".txt"), ("json", json, ".json"),
                                  ("package", settings["save_package"], ".package/manifest.json")):
        if not enabled:
            continue
        path = root / (str(base) + suffix)
        mode = settings[kind + "_mode"]
        previous = _digest(_previous(root, path))
        if previous is not None and mode == "error":
            raise FileExistsError(f"Result file already exists: {path}. Change filename, enable overwrite "
                                  "or choose skip. This controls file saving, not inference.")
        plans[kind] = FilePlan(root, path, mode, previous, settings["tag_separator"])
    return plans


def _publish_package(plan, image, settings):
    from base64 import b64decode
    import json
    from PIL import Image, ImageDraw, ImageFont

    root = plan.path.parent
    _previous(plan.root, plan.path)
    root.mkdir(parents=True, exist_ok=True)
    # Immutable assets keep the previous manifest readable during replacement.
    with tempfile.TemporaryDirectory(dir=root, prefix=".stage-") as tmp:
        staged = Path(tmp) / "assets"
        staged.mkdir()
        (staged / "image.png").write_bytes(b64decode(image.pop("image_png"), validate=True))
        with Image.open(staged / "image.png") as original:
            preview = original.convert("RGB") if settings["include_preview"] else None
            if preview:
                draw = ImageDraw.Draw(preview)
                try:
                    font = ImageFont.load_default(size=max(16, min(48, min(preview.size) // 28)))
                except TypeError:  # Pillow before 10.1
                    font = ImageFont.load_default()
            for number, region in enumerate(image["regions"], 1):
                region["number"] = number
                box = tuple(region["bbox"])
                mask = region["mask"]
                if mask:
                    name = f"mask-{number:03}.png"
                    (staged / name).write_bytes(b64decode(mask.pop("png"), validate=True))
                    mask["path"] = name
                if settings["include_crops"]:
                    region["crop"] = f"crop-{number:03}.png"
                    with original.crop(box) as crop:
                        crop.save(staged / region["crop"])
                if preview:
                    x, y, right, bottom = box
                    draw.rectangle((x, y, right-1, bottom-1), outline="yellow", width=2)
            if preview:
                for region in image["regions"]:
                    x, y = region["bbox"][:2]
                    label = str(region["number"])
                    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                    w, h = right-left+12, bottom-top+10
                    x = max(0, min(x, preview.width-w))
                    y = max(0, min(y, preview.height-h))
                    draw.rectangle((x, y, x+w, y+h), fill="yellow")
                    draw.text((x+6-left, y+5-top), label, fill="black", font=font)
                preview.save(staged / "preview.png")
                preview.close()
        digest = sha256()
        for path in sorted(staged.iterdir()):
            digest.update(path.name.encode())
            digest.update(sha256(path.read_bytes()).digest())
        folder = "assets-" + digest.hexdigest()[:24]
        target = root / folder
        if target.resolve() != target or target.is_symlink():
            raise ValueError("Unsafe package directory")
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            for path in staged.iterdir():
                if _previous(root, target / path.name) != path.read_bytes():
                    raise FileExistsError(f"Package asset changed: {target / path.name}")
        image["image"] = folder + "/image.png"
        if settings["include_preview"]:
            image["preview"] = folder + "/preview.png"
        for region in image["regions"]:
            if region["mask"]:
                region["mask"]["path"] = folder + "/" + region["mask"]["path"]
            if "crop" in region:
                region["crop"] = folder + "/" + region["crop"]
        version = 1
        if settings.get('coordinate_profiles'):
            from .coordinate_export import annotate
            annotate(image, settings['coordinate_profiles'])
            version = 2
        manifest = json.dumps(dict(schema_version=version, **image), indent=2, ensure_ascii=False, allow_nan=False)
        return plan.write(manifest.encode("utf-8"))


def export_package(package, directory, *, index=0, mode="error", crops=False, preview=False, coordinate_profiles=None):
    """Export a frame from an in-memory or reopened package, with no inference runtime."""
    root = Path(directory).expanduser().resolve()
    settings = save_settings(dict(save_package=True, package_mode=mode,
                                  include_crops=crops, include_preview=preview))
    if coordinate_profiles is not None:
        settings = save_settings(dict(settings, coordinate_profiles=coordinate_profiles))
    images = package.data()["images"]
    if not 0 <= index < len(images):
        raise ValueError("Invalid package index")
    plans = plan_files(root, images[index]["snapshot_id"], settings, txt=False, json=False)
    write_files(plans, None, None, package=package, index=index, settings=settings)
    return plans["package"].path


def write_files(plans, text, encoded, report=None, *, package=None, index=0, settings=None):
    if "package" in plans:
        if package is None:
            raise ValueError("Connect result_package to export PNGs")
        images = package.data()["images"]
        if not 0 <= index < len(images) or not images[index]["image_png"]:
            raise ValueError("Missing result_package image at result_index")
    for kind, plan in plans.items():
        try:
            if plan.skip:
                status = "skipped"
            elif kind == "package":
                status = _publish_package(plan, images[index], settings)
            else:
                status = plan.write((text if kind == "txt" else encoded).encode("utf-8"))
        except Exception as exc:
            if report is not None:
                report.append(dict(kind=kind, path=str(plan.path), status="failed", error=str(exc)))
                exc.add_note(f"Save report: {report}")
            raise
        if report is not None:
            report.append(dict(kind=kind, path=str(plan.path), status=status))
