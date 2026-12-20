"""Shared tag matching and regional composition rules for workers and Manager."""

import re
from functools import lru_cache

from .tag_names import canonical_tag, parse_tags


GLOBAL_EXCLUDED_REGION_TAGS = {
    "1boy",
    "1girl",
    "1other",
    "2boys",
    "2girls",
    "2others",
    "3boys",
    "3girls",
    "3others",
    "4boys",
    "4girls",
    "4others",
    "5boys",
    "5girls",
    "5others",
    "6+boys",
    "6+girls",
    "6+others",
    "abstract_background",
    "animal_focus",
    "aqua_background",
    "argyle_background",
    "armpit_focus",
    "ass_focus",
    "back_focus",
    "black_background",
    "black_border",
    "blue_background",
    "blue_sky",
    "blurry",
    "blurry_background",
    "blurry_foreground",
    "border",
    "breast_focus",
    "bright_background",
    "brown_background",
    "checkered_background",
    "close-up",
    "colorful_background",
    "cowboy_shot",
    "creature_focus",
    "cross_background",
    "crotch_focus",
    "dark_background",
    "depth_of_field",
    "diagonal-striped_background",
    "dithered_background",
    "dotted_background",
    "drama_layer",
    "ear_focus",
    "eye_focus",
    "feet_out_of_frame",
    "film_grain",
    "flower_focus",
    "food_focus",
    "foot_focus",
    "foot_out_of_frame",
    "footwear_focus",
    "full_body",
    "gradient_background",
    "green_background",
    "grey_background",
    "grid_background",
    "hair_focus",
    "halftone_background",
    "hand_focus",
    "heaven_condition",
    "hip_focus",
    "honeycomb_background",
    "kanji_focus",
    "lace_background",
    "leg_focus",
    "looking_ahead",
    "looking_at_another",
    "looking_at_viewer",
    "looking_away",
    "looking_back",
    "looking_to_the_side",
    "male_focus",
    "marble_background",
    "mecha_focus",
    "meme",
    "monochrome_background",
    "monster_focus",
    "mosaic_background",
    "mouth_focus",
    "multiple_boys",
    "multiple_girls",
    "multiple_others",
    "multiple_views",
    "navel_focus",
    "neck_focus",
    "night",
    "night_sky",
    "object_focus",
    "oekaki",
    "orange_background",
    "other_focus",
    "out_of_frame",
    "parody",
    "patterned_background",
    "pectoral_focus",
    "penis_focus",
    "pink_background",
    "plaid_background",
    "plant_focus",
    "pokemon_focus",
    "polka_dot_background",
    "portrait",
    "pov",
    "pov_hands",
    "purple_background",
    "pussy_focus",
    "rainbow_background",
    "red_background",
    "reflection_focus",
    "simple_background",
    "sky",
    "sky_focus",
    "solo",
    "solo_focus",
    "spiral_background",
    "splatter_background",
    "striped_background",
    "sunburst_background",
    "text_focus",
    "thigh_focus",
    "triangle_background",
    "two-tone_background",
    "upper_body",
    "vehicle_focus",
    "weapon_focus",
    "white_background",
    "white_border",
}


def composition_tags(config):
    return GLOBAL_EXCLUDED_REGION_TAGS if config.full_image_only_tags is None else set(parse_tags(config.full_image_only_tags))


def parse_regex(value):
    """One unchanged pattern per line; commas and spaces belong to patterns."""
    values = value.splitlines() if isinstance(value, str) else (value or [])
    if not isinstance(values, (list, tuple)) or any(not isinstance(v, str) for v in values):
        raise ValueError('Regex patterns must be a list of strings')
    return list(dict.fromkeys(v for v in values if v.strip()))


@lru_cache(maxsize=512)
def compile_regex(pattern):
    """Reuse compiled patterns across tag comparisons."""
    return re.compile(pattern)


class TagMatcher:
    """Literal union with explicit full-name regex patterns."""

    def __init__(self, literals=(), patterns=(), field='regex', source=None):
        self.literals = set(parse_tags(literals))
        self.patterns = parse_regex(patterns)
        self.compiled = []
        for index, pattern in enumerate(self.patterns, 1):
            try:
                self.compiled.append(compile_regex(pattern))
            except (re.error, OverflowError) as error:
                raise ValueError(f'{source or "global"}.{field} pattern {index}: {error}') from error

    def __bool__(self):
        return bool(self.literals or self.patterns)

    def __contains__(self, tag):
        tag = canonical_tag(tag)
        return tag in self.literals or any(pattern.fullmatch(tag) for pattern in self.compiled)

    def matches(self, tag):
        tag = canonical_tag(tag)
        matches = [{'kind': 'literal', 'value': tag}] if tag in self.literals else []
        matches.extend({'kind': 'regex', 'pattern': p.pattern}
                       for p in self.compiled if p.fullmatch(tag))
        return matches


def rule_matcher(rules, field, literals=None):
    return TagMatcher(getattr(rules, field, ()) if literals is None else literals,
                      getattr(rules, field + '_regex', ()), field + '_regex',
                      getattr(rules, 'name', None))


def source_owners(configs, tags=()):
    owners = {}
    tags = {canonical_tag(tag) for tag in tags}
    for config in configs:
        matcher = rule_matcher(config, 'only_from_source')
        for tag in matcher.literals | {t for t in tags if t in matcher}:
            owners.setdefault(tag, set()).add(config.name)
    return owners
