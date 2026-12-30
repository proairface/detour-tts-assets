// node phonemes.mjs <language> <folder with KotlinG2P's JavaScript build>
// Adds "ipa" to every sentence in training/<language>.json and <language>-test.json (what the voice says while it learns): exactly what the app will send the voice later.
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
const [language, build] = process.argv.slice(2)
const { RulePhonemizer } = await import(pathToFileURL(`${build}/kotling2p-js.mjs`))
const reader = new RulePhonemizer(language)
const file = new URL(`training/${language}.json`, import.meta.url)
// Names the large model says the English way, while our rules read them as Finnish. A wrong lesson is worse than none.
const FOREIGN = /\b(Mary|Marya|John|George|Smith|Jones|Jim|Judy|Angry|Royal|Beatles|Disney|Hong|Kongi|Layla|Boston|Shinjuku|Lamborghini|Björk|Oldi|Munro|Grant|Piaf|Kerry|Jane|Mike|Dan|Lily|Nancy|Bill|Jack|Kate|Susan|Emily|Alice|Brian|Peter|Charles)/
let skipped = 0, breaths = 0
const commas = (t) => t.split(',').length
const lessons = JSON.parse(readFileSync(file, 'utf8')).map(({ ipa, ...l }) => {
  if (l.id.startsWith('t') && FOREIGN.test(l.text)) { skipped++; return l }
  const sounds = reader.toEspeakIpa(l.text)
  // Our reader sometimes adds a breath the large model was not asked for: then sound and symbols don't match.
  if (commas(sounds) !== commas(l.text)) { breaths++; return l }
  return { ...l, ipa: sounds }
})
// The same layout pick_sentences.py writes.
writeFileSync(file, '[\n' + lessons.map((l) => '{\n' + Object.entries(l).map(([k, v]) => `${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(',\n') + '\n}').join(',\n') + '\n]')
const test = new URL(`training/${language}-test.json`, import.meta.url)
const lines = JSON.parse(readFileSync(test, 'utf8')).map(({ text }) => JSON.stringify({ text, ipa: reader.toEspeakIpa(text) }))
writeFileSync(test, '[\n' + lines.join(',\n') + '\n]\n')
console.log(lessons.length, 'sentences,', skipped, 'without ipa because of a foreign name,', breaths, 'because of a breath')
