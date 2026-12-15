"""Small fixed score set for interactive and offline rule demonstrations."""
from .cascade import compile_plan, region_uid
from .evidence import Bundle


def example(face_rules=None):
    stages=[]
    frame=dict(image_id='rule-demo',image_index=0,image_size=[200,100],geometry={},detectors={},
               full_image=dict(general={'scene':.9,'smile':.7},character={},ratings={'general':.9}))
    parents=[None,None]
    for level,(name,values) in enumerate([
            ('body',[{'shirt':.8,'blue_eyes':.6},{'hat':.8}]),
            ('face',[{'blue_eyes':.9,'smile':.7,'pigeon-toed':.5},{'red_eyes':.9}]),
            ('eyes',[{'blue_eyes':.95},{'red_eyes':.96}])],1):
        settings=(face_rules or {}) if name=='face' else {}
        stages.append(dict(stage_id=name,parent_stage=stages[-1]['stage_id'] if stages else None,
                           kind='yolo',detector=dict(name=name,model_path='example.pt',**settings)))
        rows=frame['detectors'][name]=[]
        for i,scores in enumerate(values):
            parent=parents[i]
            index=0 if parent else i
            uid=region_uid(frame['image_id'],name,parent,index)
            parents[i]=uid
            rows.append(dict(region_id=i,region_uid=uid,parent_region_uid=parent,stage_id=name,depth=level,
                             bbox=[100*i,0,100*i+100//level,100//level],local_detection_index=index,
                             general=scores,character={'alice':.8} if name=='face' and not i else {},ratings={}))
    plan=compile_plan(dict(schema_version=1,stages=stages)).data()
    frame.update(source_settings=[s['detector'] for s in plan['stages']],cascade=dict(plan=plan,nested_rules=True))
    return Bundle.pack('evidence',dict(model={'model_id':'rule-demo'},frames=[frame]))
