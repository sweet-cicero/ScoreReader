// Read the complete voice. Keep decorations on barlines as well as notes.
'use strict';

const fs = require('node:fs');
const abcjs = require('abcjs');
const abc = fs.readFileSync(0, 'utf8');
const tunes = abcjs.parseOnly(abc);
if (tunes.length !== 1 || tunes[0].warnings?.length) {
    throw new Error(JSON.stringify(tunes[0]?.warnings || 'Expected one tune.'));
}

const marks = [];
const tempos = [];
const durations = [];
let position = 0;
let scale = 1;
let barStart = 0;

function sideOf(item, kind) {
    if (item.el_type !== 'bar') return item.positioning?.[kind + 'Position'] || '';
    // abcjs omits the side on a barline. Read the last placement instruction in that measure.
    let side = '';
    const before = abc.slice(barStart, item.startChar);
    for (const field of before.matchAll(/"[^"\n]*"|\[I:(ornament|dynamic) (above|below)\]/g)) {
        if (field[1] === kind) side = field[2];
    }
    return side;
}

for (const line of tunes[0].lines) {
    if (!line.staff) continue;
    if (line.staff.length !== 1 || line.staff[0].voices.length !== 1) {
        throw new Error('Expected one voice.');
    }
    for (const item of line.staff[0].voices[0]) {
        if (item.el_type === 'tempo') {
            if (item.preString && !item.bpm && !item.duration && !item.postString) {
                tempos.push([durations.length, position, null, item.preString]);
            } else {
                if (item.duration?.length !== 1 || !item.bpm) throw new Error('Expected a numeric tempo.');
                tempos.push([durations.length, position, item.duration[0], item.bpm]);
            }
        }
        for (const name of item.decoration || []) {
            if (name === 'fine') {
                marks.push([durations.length, position, name, sideOf(item, 'ornament')]);
            }
            if (name === 'breath') {
                marks.push([durations.length, position, name, item.positioning?.ornamentPosition || '']);
            }
            if (/^(crescendo|diminuendo)[()]$/.test(name)) {
                marks.push([durations.length, position, name, sideOf(item, 'dynamic')]);
            }
        }
        for (const group of item.chord || []) {
            for (const text of group.name.split('\n')) {
                marks.push([durations.length, position, text, group.position]);
            }
        }
        if (item.el_type === 'bar' && position > 0) {
            durations.push(position);
            barStart = item.endChar;
            position = 0;
        }
        if (item.startTriplet) scale = item.tripletMultiplier;
        if (item.el_type === 'note') position += 4 * item.duration * scale;
        if (item.endTriplet) scale = 1;
    }
}
if (position > 0) durations.push(position);
process.stdout.write(JSON.stringify({ durations, marks, tempos }));
