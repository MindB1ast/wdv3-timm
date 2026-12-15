"""ComfyUI ports for opt-in WD model scheduling."""
from comfy_api.latest import io
from .Scripts.model_schedule import DEFAULTS, settings
from .comfy_ensemble import Member, Ensemble, CATEGORIES, METHODS, SCOPES, example_model

MODEL = io.Custom('WDV3_MODEL')
MEMBERS = io.Custom('WDV3_WD_MEMBERS')
SCHEDULE = io.Custom('WDV3_MODEL_SCHEDULE')
CATEGORY = 'WDV3/Ensemble'


class WDMember(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3WDMember',display_name='WDV3 WD Ensemble Member',category=CATEGORY,
            description='Добавляет одну WD-модель в цепочку участников. Задайте уникальное имя и область применения.',
            inputs=[MODEL.Input('wd_model',tooltip='Одна модель из Load Tagger Model.'),
                io.String.Input('member_id',default='A',tooltip='Уникальный ID для selected и отчёта.'),
                io.Combo.Input('scope',options=list(SCOPES),tooltip='all — кадр и регионы, full — только кадр, regions — только регионы.'),
                io.String.Input('sources',default='',tooltip='Имена регионов через запятую, например body/face. Пусто — все.'),
                io.Float.Input('weight',default=1.,min=0.,max=100000.,step=.1,tooltip='Вес в weighted_mean. Ноль исключает оценку из среднего.'),
                io.Int.Input('memory_mb',default=0,min=0,tooltip='Оценка пика памяти в МиБ с учётом батча. 0 — запуск отдельно.'),
                MEMBERS.Input('previous_members',optional=True,tooltip='Участники предыдущей ноды WD Ensemble Member.')],
            outputs=[MEMBERS.Output('members',tooltip='Список участников для следующего Member или WD Tagger Ensemble.')])

    @classmethod
    def execute(cls,wd_model,member_id,scope,sources,weight,memory_mb,previous_members=None):
        names = tuple(x.strip() for x in sources.split(',') if x.strip())
        member = Member(member_id,wd_model,scope,names,weight,memory_mb)
        return io.NodeOutput(tuple(previous_members or ()) + (member,))


class WDModelSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        help_text = dict(work_batch='Изображений в рабочем пакете',yolo_batch='Входов YOLO',sam_batch='Входов SAM',
            full_batch='Полных кадров WD',region_batch='Регионов WD',max_concurrent='Одновременно работающих моделей',
            ram_mb='Лимит RAM, МиБ (0 — доступная)',vram_mb='Лимит VRAM, МиБ (0 — доступная)',
            reserve_mb='Резерв каждого пула, МиБ',detector_mb='Пик на детектор, МиБ (0 — запуск отдельно)')
        return io.Schema(node_id='WDV3ModelSchedule',display_name='WDV3 Model Schedule',category=CATEGORY,
            description='Управляет детекцией и WD в пределах одного пакета. Явное расписание заменяет low_memory_mode.',
            inputs=[io.Combo.Input('mode',options=['sequential','parallel','auto'],tooltip='По очереди либо совместно при достаточной памяти.'),
                *[io.Int.Input(k,default=DEFAULTS[k],min=0 if k.endswith('_mb') else 1,tooltip=v)
                  for k,v in help_text.items()],
                io.Boolean.Input('fallback',default=True,tooltip='При нехватке памяти повторить один раз отдельно с половинным батчем.')],
            outputs=[SCHEDULE.Output('schedule',tooltip='Лимиты пакета, памяти и параллельности WD Tagger Ensemble.')])

    @classmethod
    def execute(cls,**values):
        return io.NodeOutput(settings(values))


class WDEnsemble(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs = [MEMBERS.Input('members',tooltip='Последний WD Ensemble Member в цепочке.')]
        for cat in CATEGORIES:
            inputs.extend([io.Combo.Input(cat,options=list(METHODS),tooltip='Максимум, взвешенное среднее или один участник до порогов.'),
                io.String.Input(cat+'_member',default='A',tooltip='ID участника для selected. В остальных режимах не используется.')])
        inputs.append(SCHEDULE.Input('schedule',optional=True,tooltip='Model Schedule. По умолчанию модели запускаются по очереди.'))
        return io.Schema(node_id='WDV3WDEnsemble',display_name='WDV3 WD Tagger Ensemble',category=CATEGORY,
            description='Объединяет оценки по категории и имени тега. Подключите вместо одиночной модели.',
            inputs=inputs,outputs=[MODEL.Output('wd_model',tooltip='Ансамбль для Tag Image / Regions, Tag Folder, Collect Evidence или Save Pipeline Config.')])

    @classmethod
    def execute(cls,members,schedule=None,**values):
        policies = {cat:dict(method=values[cat],member=values[cat+'_member']) for cat in CATEGORIES}
        return io.NodeOutput(Ensemble(members,policies,schedule))


class WDEnsembleExample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='WDV3EnsembleExample',display_name='WDV3 Ensemble Example',category=CATEGORY,
            description='Тестовые оценки на CPU без скачивания весов. Для своих изображений замените оба выхода моделей и IMAGE.',
            inputs=[],outputs=[io.Image.Output('images',tooltip='Один тестовый кадр.'),
                MODEL.Output('model_a',tooltip='A: smile 0.75, hat 0.25.'),
                MODEL.Output('model_b',tooltip='B: smile 0.125, hat 0.875.')])

    @classmethod
    def execute(cls):
        import torch
        return io.NodeOutput(torch.ones(1,16,16,3),example_model('A'),example_model('B'))


NODE_CLASSES = [WDMember,WDModelSchedule,WDEnsemble,WDEnsembleExample]
