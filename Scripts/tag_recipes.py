"""Adapters for the persistent policies in Region Tag Rules."""
from copy import deepcopy
from .tag_utils import REGEX_RULE_FIELDS


FIELDS = dict(general_threshold='region_gen_threshold', character_threshold='region_char_threshold',
              remove_from_regions='remove_tags_from_region',remove_from_full='remove_tags_from_full',
              add_to_regions='add_tags_to_region',require_full_confirmation='exclude_from_region',
              allowed_tags='allowed_tags',only_from_source='only_from_source',
              full_image_only_tags='full_image_only_tags')
FIELDS.update({name+'_regex':name+'_regex' for name in REGEX_RULE_FIELDS})


def describe(field):
    base = FIELDS[field].removesuffix('_regex')
    return {
        'region_gen_threshold':('local','self','score > general_threshold','threshold'),
        'region_char_threshold':('local','self','score > character_threshold','threshold'),
        'remove_tags_from_region':('local','self','совпадение имени','subtract'),
        'remove_tags_from_full':('caption','contribution','есть детекции → запрет вклада full','subtract'),
        'add_tags_to_region':('local','self','регион найден','add_literal'),
        'exclude_from_region':('caption','contribution','тег отсутствует в full.own; регион сохраняется','subtract'),
        'allowed_tags':('local','self','непустой список или regex','intersect'),
        'only_from_source':('caption','contribution','origin не среди владельцев','subtract'),
        'full_image_only_tags':('local','self','все регионы, вклад только full','subtract')
    }[base]


def copy_field(settings,field,rid,enabled=False):
    from .custom_rules import validate
    phase,target,_,action = describe(field)
    key = FIELDS[field]
    original = deepcopy(settings)
    value = original.get(key)
    original[key] = (0. if action=='threshold' else {} if action=='add_literal' else [])
    tags = dict(mode='selected',category='both')
    if action=='threshold':
        tags.update(mode='all',category='general' if field=='general_threshold' else 'character')
    elif key.endswith('_regex'):
        tags['regex'] = value
    else:
        tags['literal'] = list(value or [])
    recipe = dict(schema_version=1,id=rid,enabled=enabled,phase=phase,anchors=dict(relation='regions'),
                  source=dict(relation='full' if key.startswith('remove_tags_from_full') else 'self'),
                  target=dict(relation=target),tags=tags,action=action,recipe=dict(field=field,value=value))
    return original,validate(recipe)


def adapt(config):
    from .configs import DetectorConfig
    data = config.to_dict()
    for rule in config.custom_rules:
        if rule['enabled'] and 'recipe' in rule:
            recipe = rule['recipe']
            data[FIELDS[recipe['field']]] = recipe['value']
    return DetectorConfig.from_dict(data)
