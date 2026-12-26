import {readFileSync,writeFileSync} from 'node:fs';
import {stripTypeScriptTypes} from 'node:module';
const here = name => new URL(name, import.meta.url);
const source = readFileSync(here('deck.ts'),'utf8');
const images = Object.fromEntries([...source.matchAll(/plot:"([^"]+)"/g)].map(([,name]) =>
  [name, 'data:image/png;base64,' + readFileSync(here('../outputs/figures/'+name)).toString('base64')]));
const template = readFileSync(here('template.html'),'utf8');
writeFileSync(here('present.html'),template.replace('/* DECK */', () => stripTypeScriptTypes(source)+'\nconst images='+JSON.stringify(images)+';'));

