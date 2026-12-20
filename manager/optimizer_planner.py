"""Model-free preparation of a bounded optimizer candidate."""

from copy import deepcopy

from .optimizer_contract import ContractError, apply_changes, validate_candidate, validate_profile


def candidate_profile(profile, changes, bounds):
    """Apply one queue-selected candidate using the existing search contract."""
    changes = validate_candidate(changes, bounds)
    return apply_changes(profile, changes)


def policy_options(profile):
    """Translate the full-frame policy to the shared tag filtering operations."""
    full = validate_profile(profile)["full"]
    return {
        "general_threshold": full["gen_threshold"],
        "character_threshold": full["char_threshold"],
        "remove_tags": ", ".join(full["remove_tags"]),
        "remove_tags_regex": full["remove_tags_regex"],
        "prefix_tags": ", ".join(full["add_tags"]),
    }


def comparison_profiles(profile, *, yolo, sam):
    """Keep policy fixed while selecting explicit sources for the comparison."""
    base = validate_profile(profile)
    selected = {}
    for kind, names in (("yolo", yolo), ("sam", sam)):
        available = {d["name"] for d in base["detectors"] if d["kind"] == kind}
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or name not in available for name in names)
                or len(set(names)) != len(names)):
            raise ContractError(f"Select distinct {kind.upper()} sources from the profile")
        selected[kind] = set(names)
    variants = {"regional_base": base}
    for name, enabled in (("full", set()), ("yolo", selected["yolo"]), ("sam", selected["sam"]),
                          ("yolo_sam", selected["yolo"] | selected["sam"])):
        variant = deepcopy(base)
        for detector in variant["detectors"]:
            detector["enabled"] = detector["name"] in enabled
        variants[name] = variant
    return variants
