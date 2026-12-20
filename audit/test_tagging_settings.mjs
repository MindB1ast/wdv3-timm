import assert from 'node:assert/strict';
import {samBatchSize, scheduleValue, integerSetting, pollSeconds, repairTaggingSettings} from '../web/tagging_settings.mjs';

for (const invalid of ['', ' ', null, undefined, NaN, Infinity, false, [], {}, ', ', 'not-a-number', 1.5]) {
    assert.equal(samBatchSize(invalid), 1);
}
for (const [value, expected] of [[1,1], [4,4], ['8',8], ['2.0',2], [0,1], [-1,1], [32,16]]) {
    assert.equal(samBatchSize(value), expected);
}
const separator={name:'tag_separator',value:' | '};
const widget={name:'sam_batch_size',value:'',serializeValue:()=>''};
const node={widgets:[separator,widget]};
repairTaggingSettings(node);
assert.equal(widget.value,1);
assert.equal(widget.serializeValue(),1);
assert.equal(separator.value,' | ');
widget.value=4;assert.equal(widget.serializeValue(),4);
widget.value='';assert.equal(widget.serializeValue(),1);
widget.value='8';assert.equal(widget.serializeValue(),8);
repairTaggingSettings(node);assert.equal(widget.value,8);
repairTaggingSettings({widgets:[]});
const schedule={name:'schedule',value:''}, reserve={name:'reserve_mib',value:''},
      limit={name:'tree_limit_mib',value:0}, poll={name:'poll_seconds',value:NaN};
repairTaggingSettings({widgets:[schedule,reserve,limit,poll]});
assert.equal(schedule.value,'frame');assert.equal(reserve.value,768);
assert.equal(limit.value,4608);assert.equal(poll.value,0.25);
assert.equal(scheduleValue('staged_cpu'),'staged_cpu');assert.equal(scheduleValue('bad'),'frame');
assert.equal(integerSetting('0',768,0),0);assert.equal(integerSetting('8',1,1),8);
assert.equal(pollSeconds('0.5'),0.5);assert.equal(pollSeconds(-1),0.25);
console.log('Tagging Settings: legacy blanks, integer submission, live edits, schedule/limits and separator preservation passed');
