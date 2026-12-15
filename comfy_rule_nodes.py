"""ComfyUI fields for model-free rules and their deterministic example."""
from comfy_api.latest import io
from .Scripts import custom_rules as cr
from .Scripts.tag_recipes import FIELDS, copy_field, describe
from .Scripts.evidence import Bundle
from .comfy_pipeline_nodes import TAG_SETS, EVIDENCE, RULES
from .comfy_input_help import string_input
from .comfy_custom_rules import install

CHAIN = io.Custom('WDV3_TAG_RULES')
CONDITION = io.Custom('WDV3_TAG_CONDITION')
POST = io.Custom('WDV3_POSTPROCESSING')


def combo(name,choices,tooltip):
    return io.Combo.Input(name,options=list(choices),default=choices[0],tooltip=tooltip)


def area(relation,names='',depth=-1,**kwargs):
    return dict(relation=relation,sources=[s.strip() for s in names.split(',') if s.strip()],
                depth=None if depth==-1 else depth,**kwargs)


def chain_outputs():
    return [CHAIN.Output('custom_rules',tooltip='Упорядоченная цепочка для Region Tag Rules или Apply Tag Rules.'),
            POST.Output('postprocessing',tooltip='Те же операции для Save Pipeline Config, Tag Folder или Filter Tag Sets.')]


def make_rule(rule_id='rule_1',enabled=True,phase='local',anchors='regions',anchor_sources='',depth=-1,
              source='self',source_names='',reading_set='own',target='self',target_names='',
              mode='selected',category='general',literal='',tag_regex='',action='subtract',
              score=.5,score_policy='max',condition=None):
    value = dict(schema_version=1,id=rule_id,enabled=enabled,phase=phase,anchors=area(anchors,anchor_sources,depth),
                 source=area(source,source_names,reading_set=reading_set),target=area(target,target_names),
                 tags=dict(mode=mode,category=category,literal=literal,regex=tag_regex),
                 action=action,score_policy=score_policy,condition=condition)
    if action in ('threshold','add_literal'):
        value['score']=score
    return cr.validate(value)


class WDCustomTagRule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3CustomTagRule',display_name='WDV3 Custom Tag Rule',category='WDV3/Rules',
            description='Добавляет одно правило в конец цепочки. В Region Tag Rules привязка автоматическая. Для отдельной цепочки задайте anchor_sources.',
            inputs=[
                string_input('rule_id',default='rule_1',tooltip='Уникальное имя шага в истории.'),
                io.Boolean.Input('enabled',default=True,tooltip='Выключенный шаг хранится, но пропускается.'),
                combo('phase',['local','aggregate','caption'],'Свои теги → агрегаты снизу вверх → вклады и итог.'),
                combo('anchors',['regions','full'],'Относительно каких областей разрешать связи.'),
                string_input('anchor_sources',default='',tooltip='Имена областей через запятую. Пусто — все.'),
                io.Int.Input('depth',default=-1,min=-1,max=64,tooltip='−1 — любой уровень, 1 — корневой регион.'),
                combo('source',[*cr.RELATIONS,'literal'],'Откуда брать теги. literal задаёт явный набор.'),
                string_input('source_names',default='',tooltip='Ограничение источников по точным именам.'),
                combo('reading_set',['own','aggregate'],'own — до передачи, aggregate — на начало шага; local читает own.'),
                combo('target',[*cr.RELATIONS,'contribution','caption'],'Для caption выберите вклад области или общий итог.'),
                string_input('target_names',default='',tooltip='Фильтр имён получателей.'),
                combo('category',['general','character','both'],'Категории независимы.'),
                combo('mode',['selected','all'],'Пустой selected ничего не выбирает. all — вся категория.'),
                string_input('literal',default='',tooltip='Имена через запятую; для add_literal выберите источник literal.'),
                string_input('tag_regex',default='',multiline=True,tooltip='Полное совпадение канонического имени.'),
                combo('action',['subtract',*(a for a in cr.ACTIONS if a!='subtract')],'move удаляет у источника только принятые теги.'),
                io.Float.Input('score',default=.5,min=0,max=1,step=.01,tooltip='Порог > или ручная оценка для add_literal.'),
                combo('score_policy',['max','keep_target','take_source'],'Максимум, сохранить цель или взять оценку источника.'),
                CHAIN.Input('previous_rules',optional=True,tooltip='Предыдущие шаги в порядке подключения.'),
                CONDITION.Input('condition',optional=True,tooltip='Проверять перед действием для каждого тега.')],
            outputs=chain_outputs())

    @classmethod
    def execute(cls,previous_rules=None,**fields):
        chain=cr.rules([*(previous_rules or []),make_rule(**fields)])
        return io.NodeOutput(chain,chain)


class WDTagRuleCondition(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3TagRuleCondition',display_name='WDV3 Tag Rule Condition',category='WDV3/Rules',
            description='Проверяет тег или наличие области. Подключите два условия для all/any или одно для not.',
            inputs=[combo('test',[*cr.TESTS,'all','any','not'],'Проверка или логическая операция.'),
                    combo('relation',cr.RELATIONS,'Области относительно anchor.'),
                    string_input('source_names',default='',tooltip='Имена через запятую.'),
                    combo('reading_set',['own','aggregate'],'Снимок собственных тегов или агрегат перед шагом.'),
                    combo('quantifier',['any','all'],'Хотя бы одна или все из непустого набора.'),
                    string_input('condition_tag',default='',tooltip='Пусто — проверять текущий тег.'),
                    io.Float.Input('score',default=.5,min=0,max=1,step=.01,tooltip='Строго больше для score_above.'),
                    CONDITION.Input('left',optional=True),CONDITION.Input('right',optional=True)],
            outputs=[CONDITION.Output('condition',tooltip='Условие для Custom Tag Rule или составной проверки.')])

    @classmethod
    def execute(cls,test,relation,source_names,reading_set,quantifier,condition_tag,score,left=None,right=None):
        if test in ('all','any','not'):
            if left is None or (test!='not' and right is None):
                raise ValueError(f'condition.{test}: подключите left' + (' и right' if test!='not' else ''))
            return io.NodeOutput({test:left if test=='not' else [left,right]})
        value=dict(test=test,area=area(relation,source_names,reading_set=reading_set),quantifier=quantifier)
        if condition_tag.strip():
            value['tag']=condition_tag
        if test=='score_above':
            value['score']=score
        return io.NodeOutput(value)


class WDCombineTagRules(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3CombineTagRules',display_name='WDV3 Combine Tag Rules',category='WDV3/Rules',
            description='Сначала первая цепочка, затем вторая. Имена шагов должны различаться.',
            inputs=[CHAIN.Input('first'),CHAIN.Input('second')],outputs=chain_outputs())

    @classmethod
    def execute(cls,first,second):
        chain=cr.rules([*first,*second])
        return io.NodeOutput(chain,chain)


class WDApplyTagRules(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3ApplyTagRules',display_name='WDV3 Apply Tag Rules',category='WDV3/Rules',
            description='Применяет local без моделей. Merge Tag Sets выполнит aggregate и caption. Для нескольких правил соедините их до Apply.',
            inputs=[TAG_SETS.Input('tag_sets'),CHAIN.Input('custom_rules')],
            outputs=[TAG_SETS.Output('tag_sets',tooltip='Собственные теги, история и ожидающие правила для Merge Tag Sets или Inspect.')])

    @classmethod
    def execute(cls,tag_sets,custom_rules):
        return io.NodeOutput(install(tag_sets,custom_rules))


class WDCopyBasicRule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        descriptions = '\n'.join(f"{key}: {' · '.join(describe(key))}" for key in FIELDS)
        return io.Schema(node_id='WDV3CopyBasicRule',display_name='WDV3 Copy Basic Rule',category='WDV3/Rules',
            description='Копирует одно поле из Region Tag Rules. Выход rules отключает исходное поле, копия выключена до enabled. Источник — self или full для remove_from_full.',
            inputs=[RULES.Input('rules'),combo('field',list(FIELDS),descriptions),
                    string_input('rule_id',default='basic_copy',tooltip='Имя копии.'),
                    io.Boolean.Input('enabled',default=False,tooltip='Включить копию вместо исходного поля.')],
            outputs=[RULES.Output('rules',tooltip='Настройки с нейтральным полем и копией для YOLO или SAM.'),
                     CHAIN.Output('custom_rules',tooltip='Отдельная копия для другого Region Tag Rules.')])

    @classmethod
    def execute(cls,rules,field,rule_id,enabled):
        neutral,copy=copy_field(dict(rules),field,rule_id,enabled)
        neutral['custom_rules']=cr.rules([*neutral.get('custom_rules',[]),copy])
        return io.NodeOutput(Bundle.pack('rules',neutral),[copy])


class WDTagRuleExample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3TagRuleExample',display_name='WDV3 Tag Rule Example',category='WDV3/Tests',
            description='Фиксированные оценки двух людей, лиц и глаз. Не загружает модели. rules применяется к лицам.',
            inputs=[RULES.Input('rules',optional=True)],
            outputs=[EVIDENCE.Output('evidence',tooltip='Тестовые оценки body → face → eyes для Filter Tag Sets.')])

    @classmethod
    def execute(cls,rules=None):
        from .Scripts.rule_example import example
        return io.NodeOutput(example(dict(rules or {})))


NODE_CLASSES=[WDCustomTagRule,WDTagRuleCondition,WDCombineTagRules,WDApplyTagRules,WDCopyBasicRule,WDTagRuleExample]
