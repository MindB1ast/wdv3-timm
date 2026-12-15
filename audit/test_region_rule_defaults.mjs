import assert from 'node:assert/strict';
import {childRouteDefault, tagEnabledDefault, repairRegionRuleDefaults} from '../web/region_rule_defaults.mjs';

for (const value of ['', '  ', null, undefined]) {
    assert.equal(childRouteDefault(value), 'separate');
    assert.equal(tagEnabledDefault(value), true);
}
assert.equal(childRouteDefault('merge_to_parent'), 'merge_to_parent');
assert.equal(childRouteDefault('invalid'), 'invalid');
assert.equal(tagEnabledDefault(false), false);
assert.equal(tagEnabledDefault('invalid'), 'invalid');
const route = {name:'child_tag_route', value:'', serializeValue:()=>''};
const enabled = {name:'tag_enabled', value:'', serializeValue:()=>''};
const literal = {name:'add_to_regions', value:'person'};
repairRegionRuleDefaults({widgets:[literal, route, enabled]});
assert.equal(route.value, 'separate');
assert.equal(enabled.value, true);
assert.equal(literal.value, 'person');
route.value='merge_to_parent'; enabled.value=false;
assert.equal(route.serializeValue(), 'merge_to_parent');
route.value='subtract_from_parent';
repairRegionRuleDefaults({widgets:[route]});
assert.equal(route.serializeValue(), 'subtract_from_parent');
assert.equal(enabled.serializeValue(), false);
route.value=''; enabled.value=null;
assert.equal(route.serializeValue(), 'separate');
assert.equal(enabled.serializeValue(), true);
repairRegionRuleDefaults({widgets:[]});
const widgets=['wd_view_enabled','padding_unit','padding_value','background_color'].map(name=>({name,value:''}));
repairRegionRuleDefaults({widgets});
assert.deepEqual(widgets.map(w=>w.serializeValue()),[false,'px',0,'#FFFFFF']);
const saved=[true,'percent',10,'#0000FF'];
widgets.forEach((w,i)=>w.value=saved[i]);
repairRegionRuleDefaults({widgets});
assert.deepEqual(widgets.map(w=>w.serializeValue()),saved);
console.log('Region Tag Rules: legacy restore/submission defaults and explicit values preserved');
