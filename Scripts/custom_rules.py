"""Versioned tag rules. Selectors resolve only within a single frame."""
from copy import deepcopy
from .tag_names import parse_tags
from .tag_utils import TagMatcher, parse_regex

RELATIONS = ('self', 'parent', 'children', 'descendants', 'full')
ACTIONS = ('union', 'copy', 'subtract', 'intersect', 'replace_selected', 'move',
           'add_literal', 'threshold')
TESTS = ('tag_present', 'tag_absent', 'score_above', 'regions_exist')
CATEGORIES = ('general', 'character')


def validate(value):
    rid = value.get('id') if isinstance(value, dict) else None

    def check(ok, field, reason='недопустимое значение'):
        if not ok:
            raise ValueError(f'rule_id={rid}: {field}: {reason}')

    def fields(obj, allowed, field):
        check(isinstance(obj, dict), field)
        for key in obj:
            check(key in allowed, f'{field}.{key}', 'неизвестное поле')

    def score(number, field):
        check(type(number) in (float, int) and 0 <= number <= 1, field)

    def area(obj, field, choices):
        fields(obj, ('relation', 'sources', 'depth', 'reading_set'), field)
        check(obj.get('relation') in choices, field + '.relation')
        names = obj.setdefault('sources', [])
        check(isinstance(names, list) and all(isinstance(s, str) and s.strip() for s in names),
              field + '.sources')
        depth = obj.get('depth')
        check(depth is None or type(depth) is int and depth >= 0, field + '.depth')
        reading = obj.setdefault('reading_set', 'own' if phase == 'local' else 'aggregate')
        check(reading in ('own', 'aggregate') and (phase != 'local' or reading == 'own'),
              field + '.reading_set')

    def condition(obj):
        fields(obj, ('all','any','not','test','area','tag','quantifier','score','category'), 'condition')
        for key in ('all','any','not'):
            if key in obj:
                children = [obj[key]] if key == 'not' else obj[key]
                check(len(obj) == 1 and isinstance(children, list) and children, 'condition.' + key)
                for child in children:
                    condition(child)
                return
        check(obj.get('test') in TESTS, 'condition.test')
        area(obj.get('area'), 'condition.area', RELATIONS)
        check(obj.setdefault('quantifier', 'any') in ('any','all'), 'condition.quantifier')
        check(obj.get('category', 'current') in (*CATEGORIES, 'current'), 'condition.category')
        if 'tag' in obj:
            check(isinstance(obj['tag'], str) and len(parse_tags(obj['tag'])) == 1, 'condition.tag')
            obj['tag'] = parse_tags(obj['tag'])[0]
        if obj['test'] == 'score_above':
            score(obj.get('score'), 'condition.score')

    check(isinstance(rid, str) and rid.strip(), 'id')
    rule = deepcopy(value)
    fields(rule, ('schema_version','operation','id','enabled','phase','anchors','source','target',
                  'tags','condition','action','score_policy','score','recipe'), 'rule')
    check(type(rule.get('schema_version')) is int and rule['schema_version'] == 1, 'schema_version')
    check(rule.setdefault('operation','custom_rule') == 'custom_rule', 'operation')
    check(type(rule.setdefault('enabled', True)) is bool, 'enabled')
    phase = rule.get('phase')
    check(phase in ('local','aggregate','caption'), 'phase')
    action = rule.get('action')
    check(action in ACTIONS, 'action')
    area(rule.get('anchors'), 'anchors', ('regions','full'))
    area(rule.get('source'), 'source', (*RELATIONS,'literal'))
    area(rule.get('target'), 'target', ('contribution','caption') if phase == 'caption' else RELATIONS)
    if rule['anchors']['relation']=='full':
        check(rule['source']['relation']!='parent','source.relation')
        check(rule['target']['relation']!='parent','target.relation')
    literal = rule['source']['relation'] == 'literal'
    if literal:
        check(action in ('subtract','intersect','add_literal'), 'source')
    if action == 'move':
        check(phase != 'caption' and rule['source']['relation'] != rule['target']['relation'], 'target')
    if 'recipe' in rule:
        from .tag_recipes import FIELDS,describe
        from .tag_utils import parse_additions
        recipe = rule['recipe']
        fields(recipe,('field','value'),'recipe')
        field = recipe.get('field')
        check(isinstance(field,str) and field in FIELDS and 'value' in recipe,'recipe.field')
        expected,target,_,operation = describe(field)
        check((phase,rule['target']['relation'],action)==(expected,target,operation),'recipe.field')
        raw = recipe['value']
        if action=='threshold':
            if raw is not None:
                score(raw,'recipe.value')
        elif action=='add_literal':
            check(isinstance(raw,dict),'recipe.value')
            parse_additions(raw)
        else:
            check(raw is None or isinstance(raw,list) and all(isinstance(s,str) for s in raw),'recipe.value')
            if field.endswith('_regex'):
                TagMatcher(patterns=raw,source=rid,field='recipe.value')
    elif action in ('threshold','add_literal'):
        score(rule.get('score'), 'score')
    check(rule.setdefault('score_policy','max') in ('max','keep_target','take_source'), 'score_policy')
    tags = rule.get('tags')
    fields(tags, ('category','mode','literal','regex'), 'tags')
    check(tags.get('category') in (*CATEGORIES,'both'), 'tags.category')
    check(tags.get('mode') in ('all','selected'), 'tags.mode')
    names = tags.get('literal', [])
    check(isinstance(names, str) or isinstance(names, list) and all(isinstance(s,str) for s in names),
          'tags.literal')
    tags['literal'] = parse_tags(names)
    try:
        tags['regex'] = parse_regex(tags.get('regex'))
        TagMatcher(tags['literal'], tags['regex'])
    except ValueError as exc:
        check(False, 'tags.regex', str(exc))
    if action == 'add_literal' and 'recipe' not in rule:
        check(literal and tags['literal'] and tags['category'] != 'both', 'tags.literal')
    if rule.get('condition') is not None:
        condition(rule['condition'])
    return rule


def rules(values):
    if not isinstance(values, list):
        raise ValueError('custom_rules: expected ordered list')
    result = [validate(value) for value in values]
    unique_ids(result)
    return result


def unique_ids(chain):
    seen = set()
    for rule in chain:
        if rule['operation'] == 'custom_rule':
            if rule['id'] in seen:
                raise ValueError(f"rule_id={rule['id']}: id: duplicate")
            seen.add(rule['id'])


class MissingParent(Exception):
    """Skip the anchor, even under a negated condition."""


class Areas:
    def __init__(self, frame):
        self.records = {'full':frame['full_image']}
        self.names = {'full':'full'}
        self.declared = set(frame['detectors']) | {'full'}
        self.children = {}
        for name, rows in frame['detectors'].items():
            for row in rows:
                uid = row.get('region_uid') or f"{name}:{row['region_id']}"
                if uid in self.records:
                    raise ValueError(f'duplicate region_uid: {uid}')
                self.records[uid] = row
                self.names[uid] = name
                self.children.setdefault(row.get('parent_region_uid'), []).append(uid)

    def select(self, area, anchor=None):
        relation = area['relation']
        if relation == 'regions':
            keys = set(self.records) - {'full'}
        elif relation == 'full':
            keys = ['full']
        elif relation == 'self':
            keys = [anchor]
        elif relation == 'parent':
            parent = self.records[anchor].get('parent_region_uid')
            if parent not in self.records:
                raise MissingParent
            keys = [parent]
        elif relation in ('children','descendants'):
            keys = list(self.children.get(anchor, []))
            if relation == 'descendants':
                seen = set()
                for key in keys:
                    if key in seen:
                        raise ValueError(f'cycle: region_uid={key}')
                    seen.add(key)
                    keys.extend(self.children.get(key, []))
        else:
            return []
        return sorted(k for k in keys if (not area.get('sources') or self.names[k] in area['sources'])
                      and (area.get('depth') is None or self.records[k].get('depth',0 if k=='full' else 1) == area['depth']))

    def check_sources(self, rule):
        def walk(obj):
            if isinstance(obj, dict):
                if 'relation' in obj:
                    unknown = set(obj['sources']) - self.declared
                    if unknown:
                        raise ValueError(f"rule_id={rule['id']}: sources: {sorted(unknown)}")
                for child in obj.values():
                    walk(child)
            elif isinstance(obj, list):
                for child in obj:
                    walk(child)
        walk(rule)


def above(value, threshold, rid):
    if value is None:
        raise ValueError(f'rule_id={rid}: score: missing capabilities')
    return value > threshold


def matches(condition, areas, anchor, read, category, tag, rid):
    if condition is None:
        return True
    for op, combine in [('all',all), ('any',any), ('not',lambda values: not values[0])]:
        if op in condition:
            children = [condition[op]] if op == 'not' else condition[op]
            return combine([matches(c, areas, anchor, read, category, tag, rid) for c in children])
    area = condition['area']
    keys = areas.select(area, anchor)
    if condition['test'] == 'regions_exist':
        return bool(keys)
    name = condition.get('tag',tag)
    cat = condition.get('category','current')
    def test(key):
        scores = read(key,area)[category if cat == 'current' else cat]
        if condition['test'] == 'score_above':
            return name in scores and above(scores[name], condition['score'], rid)
        return (name in scores) == (condition['test'] == 'tag_present')
    return bool(keys) and (all if condition['quantifier']=='all' else any)(test(k) for k in keys)
