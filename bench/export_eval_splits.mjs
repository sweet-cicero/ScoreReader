#!/usr/bin/env node
// Exports truth JSON files and creates strict zero-leakage, base_id-grouped Dev / Locked-Holdout
// splits for thick photocopies and hand-copied scans in out/eval/ (gitignored).
// Leaves out/eval/clean_dev.json, out/eval/clean_holdout.json, and existing clean truth files untouched.
//
// Usage:
//   node --experimental-strip-types bench/export_eval_splits.mjs \
//     --litchoir "$HOME/Projects/LitChoir" \
//     --categories bench/scan_categories.json \
//     --out out/eval
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join, resolve} from 'node:path';

const args = process.argv.slice(2);
const flag = (name, fallback = null) => {
  const idx = args.indexOf(name);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : fallback;
};

const litchoir = resolve(flag('--litchoir', join(process.env.HOME, 'Projects/LitChoir')));
const categoriesPath = resolve(flag('--categories', 'bench/scan_categories.json'));
const kitCasesPath = resolve(flag('--kit-cases', join(litchoir, 'tmp/omr-test/cases.json')));
const outDir = resolve(flag('--out', 'out/eval'));

const cleanDevPath = join(outDir, 'clean_dev.json');
const cleanHoldoutPath = join(outDir, 'clean_holdout.json');
if (!existsSync(cleanDevPath) || !existsSync(cleanHoldoutPath)) {
  throw new Error(`Expected clean_dev.json and clean_holdout.json inside ${outDir}`);
}

const cleanDev = JSON.parse(readFileSync(cleanDevPath, 'utf8'));
const cleanHoldout = JSON.parse(readFileSync(cleanHoldoutPath, 'utf8'));
// Read base_id sets into memory only; never log or print holdout IDs/base_ids.
const cleanDevBases = new Set(cleanDev.cases.map((c) => c.base_id));
const cleanHoldoutBases = new Set(cleanHoldout.cases.map((c) => c.base_id));
const cleanIds = new Set([...cleanDev.cases.map((c) => c.id), ...cleanHoldout.cases.map((c) => c.id)]);

const categories = JSON.parse(readFileSync(categoriesPath, 'utf8'));
const kitCases = existsSync(kitCasesPath) ? JSON.parse(readFileSync(kitCasesPath, 'utf8')).cases : [];
const kitLayoutById = new Map(kitCases.map((c) => [c.id, c.layout]));
const kitBaseIds = new Set(kitCases.map((c) => c.id.split('--')[0]));

const {hymns, sourcePath} = await import(join(litchoir, 'app/src/catalog.ts'));
const {abcText, scoreParts, wordsOf} = await import(join(litchoir, 'app/src/notes.ts'));
const abcjs = createRequire(join(litchoir, 'app/package.json'))('abcjs');
const hymnById = new Map(hymns.map((h) => [h.id, h]));

const round = (v) => Math.round(v * 1e6) / 1e6;

function voicesOf(tune) {
  const voices = [];
  for (const [line, music] of tune.lines.entries()) {
    let voice = 0;
    for (const staff of music.staff ?? []) {
      for (const elements of staff.voices ?? []) {
        voices[voice] ??= [];
        for (const element of elements) voices[voice].push({line, element});
        voice++;
      }
    }
  }
  return voices;
}

function parseStaves(stavesSpec, parts) {
  if (!stavesSpec) return [parts];
  const groups = [];
  let current = null;
  for (const tok of stavesSpec.replaceAll('(', ' ( ').replaceAll(')', ' ) ').trim().split(/\s+/)) {
    if (!tok) continue;
    if (tok === '(') {
      current = [];
    } else if (tok === ')') {
      if (current && current.length) groups.push(current);
      current = null;
    } else if (parts.includes(tok)) {
      if (current !== null) current.push(tok);
      else groups.push([tok]);
    }
  }
  return groups.length ? groups : [parts];
}

function writtenNotesAndRests(tune, parts) {
  const tracks = tune.setUpAudio({}).tracks;
  const voices = voicesOf(tune);
  const outNotes = {};
  const outRests = {};
  for (const [index, part] of parts.entries()) {
    const sounds = new Map();
    for (const sound of tracks[index] ?? []) {
      if (sound.cmd === 'note') {
        const list = sounds.get(sound.startChar) ?? [];
        list.push(sound);
        sounds.set(sound.startChar, list);
      }
    }
    const notes = [];
    const rests = [];
    let position = 0;
    let tuplet = 1;
    for (const {line, element} of voices[index] ?? []) {
      if (element.el_type === 'bar') {
        position = round(position);
        continue;
      }
      if (element.el_type !== 'note' || element.duration === undefined) continue;
      if (element.startTriplet) tuplet = element.tripletMultiplier ?? 1;
      const beats = element.duration * 4 * tuplet;
      if (element.endTriplet) tuplet = 1;
      if (element.rest) {
        rests.push({at: round(position), len: round(beats), line});
        position += beats;
        continue;
      }
      const heard = sounds.get(element.startChar);
      if (heard?.length) {
        const lyric = element.lyric?.[0];
        const syllable = lyric?.syllable?.trim();
        notes.push({
          at: round(position),
          len: round(beats),
          midi: [...new Set(heard.map((s) => s.pitch))].sort((a, b) => b - a),
          ...(syllable ? {syl: syllable, div: lyric.divider} : {}),
          line,
        });
      } else if (element.pitches?.some((p) => p.endTie) && notes.length) {
        notes.at(-1).len = round(notes.at(-1).len + beats);
      }
      position += beats;
    }
    outNotes[part] = notes;
    outRests[part] = rests;
  }
  return {parts: outNotes, rests: outRests};
}

const truthDir = join(outDir, 'truth');
mkdirSync(truthDir, {recursive: true});

let excludedCleanHoldoutScores = 0;
const excludedCleanHoldoutBases = new Set();
const eligibleCases = [];

for (const rec of categories.scores) {
  const {id, base_id: base, category: kind} = rec;
  if (kind !== 'thick' && kind !== 'hand') {
    throw new Error(`Invalid category ${kind} for ${id}`);
  }
  if (cleanIds.has(id)) {
    throw new Error(`Category entry collides with clean split ID: ${id}`);
  }
  if (cleanHoldoutBases.has(base)) {
    excludedCleanHoldoutScores++;
    excludedCleanHoldoutBases.add(base);
    continue;
  }

  const [, suf] = id.split('--');
  const hymn = hymnById.get(base);
  if (!hymn?.music) throw new Error(`Missing hymn music for ${id}`);
  const sIdx = suf ? parseInt(suf.slice(1), 10) - 1 : 0;
  const score = hymn.scores[sIdx];
  const rel = sourcePath(hymn, score.file);
  const pdfInChoir = join(litchoir, 'CHOIR', rel);
  const pdfPath = existsSync(pdfInChoir) ? pdfInChoir : join(litchoir, score.file);
  if (!existsSync(pdfPath)) throw new Error(`Missing PDF for ${id}: ${pdfPath}`);

  const info = execFileSync('pdfinfo', [pdfPath], {encoding: 'utf8'});
  const pageCount = parseInt(info.match(/Pages:\s+(\d+)/)?.[1] ?? '1', 10);
  const pages = score.pages ?? Array.from({length: pageCount}, (_, i) => i + 1);
  const parts = scoreParts(hymn.music);
  const layout = kitLayoutById.get(id) ?? parseStaves(hymn.music.staves, parts);

  const tune = abcjs.parseOnly(abcText(hymn.music, parts))[0];
  const {parts: partNotes, rests: partRests} = writtenNotesAndRests(tune, parts);
  const words = wordsOf(hymn.music, layout[0][0]);

  const truth = {
    id,
    base_id: base,
    name: hymn.name,
    kind,
    pdf: pdfPath,
    pages,
    layout,
    key: hymn.music.key,
    meter: hymn.music.meter ?? 'none',
    clefs: Object.fromEntries(parts.map((p) => [p, hymn.music.clefs?.[p] ?? 'treble'])),
    words,
    parts: partNotes,
    rests: partRests,
  };
  writeFileSync(join(truthDir, `${id}.json`), JSON.stringify(truth) + '\n', 'utf8');

  const noteCount = Object.values(partNotes).reduce((sum, list) => sum + list.reduce((s, n) => s + n.midi.length, 0), 0);
  const restCount = Object.values(partRests).reduce((sum, list) => sum + list.length, 0);
  eligibleCases.push({
    id,
    base_id: base,
    kind,
    pdf: pdfPath,
    pages,
    layout,
    meter: truth.meter,
    note_count: noteCount,
    rest_count: restCount,
    in_kit: kitBaseIds.has(base),
  });
}

// Group globally by base_id across thick and hand so no base_id ever crosses Dev/Holdout.
const byBase = new Map();
for (const c of eligibleCases) {
  const list = byBase.get(c.base_id) ?? [];
  list.push(c);
  byBase.set(c.base_id, list);
}

const baseSide = new Map(); // base_id -> 'dev' | 'holdout'
const thickEligible = [];
const handOnlyEligible = [];

for (const [base, group] of byBase.entries()) {
  if (group.some((c) => c.in_kit) || cleanDevBases.has(base)) {
    baseSide.set(base, 'dev');
  } else {
    const hash = createHash('sha256').update(`scoreread-v1:${base}`).digest('hex');
    const thickCnt = group.filter((c) => c.kind === 'thick').length;
    const handCnt = group.filter((c) => c.kind === 'hand').length;
    const item = {base, group, hash, thickCnt, handCnt};
    if (thickCnt > 0) thickEligible.push(item);
    else handOnlyEligible.push(item);
  }
}

thickEligible.sort((a, b) => a.hash.localeCompare(b.hash));
handOnlyEligible.sort((a, b) => a.hash.localeCompare(b.hash));

const TARGET_THICK_HOLDOUT = 10;
const TARGET_HAND_HOLDOUT = 63;
let thickHoldoutCount = 0;
let handHoldoutCount = 0;

for (const item of thickEligible) {
  if (
    thickHoldoutCount + item.thickCnt <= TARGET_THICK_HOLDOUT &&
    handHoldoutCount + item.handCnt <= TARGET_HAND_HOLDOUT
  ) {
    baseSide.set(item.base, 'holdout');
    thickHoldoutCount += item.thickCnt;
    handHoldoutCount += item.handCnt;
  } else {
    baseSide.set(item.base, 'dev');
  }
}

for (const item of handOnlyEligible) {
  if (handHoldoutCount + item.handCnt <= TARGET_HAND_HOLDOUT) {
    baseSide.set(item.base, 'holdout');
    handHoldoutCount += item.handCnt;
  } else {
    baseSide.set(item.base, 'dev');
  }
}

const thickDev = [];
const thickHoldout = [];
const handDev = [];
const handHoldout = [];

for (const c of eligibleCases) {
  const side = baseSide.get(c.base_id);
  if (c.kind === 'thick') {
    if (side === 'holdout') thickHoldout.push(c);
    else thickDev.push(c);
  } else {
    if (side === 'holdout') handHoldout.push(c);
    else handDev.push(c);
  }
}

for (const arr of [thickDev, thickHoldout, handDev, handHoldout]) {
  arr.sort((a, b) => a.id.localeCompare(b.id));
}

// Self-assertions (print/check integer counts only; never leak holdout IDs).
const baseSet = (arr) => new Set(arr.map((c) => c.base_id));
const intersectCount = (a, b) => {
  let n = 0;
  for (const x of a) if (b.has(x)) n++;
  return n;
};

const allDevBases = new Set([...cleanDevBases, ...baseSet(thickDev), ...baseSet(handDev)]);
const newHoldoutBases = new Set([...baseSet(thickHoldout), ...baseSet(handHoldout)]);
const allHoldoutBases = new Set([...cleanHoldoutBases, ...newHoldoutBases]);

const devHoldoutOverlap = intersectCount(allDevBases, allHoldoutBases);
const cleanHoldoutNewOverlap = intersectCount(cleanHoldoutBases, new Set([...baseSet(thickDev), ...baseSet(handDev), ...newHoldoutBases]));
const holdoutKitCount = [...thickHoldout, ...handHoldout].filter((c) => c.in_kit).length;

if (devHoldoutOverlap !== 0) throw new Error(`Dev/Holdout base_id overlap: ${devHoldoutOverlap}`);
if (cleanHoldoutNewOverlap !== 0) throw new Error(`clean_holdout overlap with new splits: ${cleanHoldoutNewOverlap}`);
if (holdoutKitCount !== 0) throw new Error(`in_kit cases in holdout: ${holdoutKitCount}`);

const writeManifest = (name, kindLabel, cases) => {
  const payload = {
    about: `${kindLabel} scan split (${name}). Generated outside git; do not commit scans or truth files.`,
    split: name,
    truth_dir: truthDir,
    count: cases.length,
    pages: cases.reduce((s, c) => s + c.pages.length, 0),
    notes: cases.reduce((s, c) => s + c.note_count, 0),
    rests: cases.reduce((s, c) => s + c.rest_count, 0),
    cases,
  };
  writeFileSync(join(outDir, `${name}.json`), JSON.stringify(payload, null, 2) + '\n', 'utf8');
  return payload;
};

const tdM = writeManifest('thick_dev', 'Thick photocopy', thickDev);
const thM = writeManifest('thick_holdout', 'Thick photocopy', thickHoldout);
const hdM = writeManifest('hand_dev', 'Hand-copied', handDev);
const hhM = writeManifest('hand_holdout', 'Hand-copied', handHoldout);

console.log(`Exported ${eligibleCases.length} truth files to ${truthDir}`);
console.log(`Excluded clean_holdout overlap: ${excludedCleanHoldoutBases.size} base_ids (${excludedCleanHoldoutScores} scores)`);
console.log(`  thick_dev     : ${tdM.count} scores (${baseSet(thickDev).size} bases), ${tdM.pages} pages, ${tdM.notes} notes, ${tdM.rests} rests`);
console.log(`  thick_holdout : ${thM.count} scores (${baseSet(thickHoldout).size} bases), ${thM.pages} pages, ${thM.notes} notes, ${thM.rests} rests (LOCKED)`);
console.log(`  hand_dev      : ${hdM.count} scores (${baseSet(handDev).size} bases), ${hdM.pages} pages, ${hdM.notes} notes, ${hdM.rests} rests`);
console.log(`  hand_holdout  : ${hhM.count} scores (${baseSet(handHoldout).size} bases), ${hhM.pages} pages, ${hhM.notes} notes, ${hhM.rests} rests (LOCKED)`);
console.log(`Self-assertions PASS: dev_holdout_overlap=${devHoldoutOverlap}, clean_holdout_new_overlap=${cleanHoldoutNewOverlap}, holdout_in_kit=${holdoutKitCount}`);
