// Makes ru/index.html, the page search engines read in Russian, from index.html.
// Run it after every change to index.html:  node docs/build_ru.js
// "node docs/build_ru.js --check" only reports whether ru/index.html is up to date.
const fs = require('fs'), path = require('path'), vm = require('vm');
const root = path.join(__dirname, '..'), out = path.join(root, 'ru', 'index.html');
let html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

const DESC = 'Visage Live меняет лицо на веб-камере в реальном времени: в Discord, OBS, Zoom и Telegram. Нужно одно фото. Бесплатно, без регистрации, видео не уходит с компьютера. Windows 10 и 11.';
const OG = 'Другое лицо на вебке в реальном времени. Бесплатно, работает в Discord, OBS, Zoom и Telegram.';

// Run the page's own setLang('ru') against stand-in elements, so both pages use the same texts and markup.
const from = html.indexOf('const VERSION ='), to = html.indexOf('const PAGE =');
if (from < 0 || to < 0) throw new Error('index.html: the text block was not found');
const els = {}, el = id => els[id] || (els[id] = {setAttribute() {}});
const box = {document: {documentElement: {}, querySelectorAll: () => [], getElementById: el}, matchMedia: () => ({matches: false}), localStorage: {}, Intl};
vm.createContext(box);
vm.runInContext(`{${html.slice(from, to)}\nsetLang('ru', false); globalThis.ru = T.ru;}`, box);
const ru = box.ru, esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function put(find, make) {
  let n = 0;
  html = html.replace(find, (...m) => { n++; return make(...m); });
  if (!n) throw new Error('index.html: nothing matches ' + find);
}
const meta = (attr, value) => put(new RegExp(`(<meta ${attr} content=")[^"]*"`), (_, a) => a + value + '"');

const body = html.indexOf('<body'), script = html.indexOf('<script>', body);
let head = html.slice(0, body), tail = html.slice(script);
html = html.slice(body, script);
put(/(<(\w+)[^>]*\sdata-i="(\w+)"[^>]*>)[^<]*(<\/\2>)/g, (_, open, tag, key, close) => {
  if (typeof ru[key] !== 'string') throw new Error('no Russian text for ' + key);
  return open + esc(ru[key]) + close;
});
for (const [id, e] of Object.entries(els)) {
  const inner = e.innerHTML !== undefined ? e.innerHTML : e.textContent !== undefined ? esc(e.textContent) : null;
  if (inner !== null) put(new RegExp(`(<(\\w+)[^>]*\\sid="${id}"[^>]*>)[^<]*(</\\2>)`), (_, open, tag, close) => open + inner + close);
}
put(/(id="cv"[^>]*aria-label=")[^"]*"/, (_, a) => a + ru.cvAlt + '"');
put('id="lRu" aria-pressed="false"', () => 'id="lRu" aria-pressed="true"');
put('id="lEn" aria-pressed="true"', () => 'id="lEn" aria-pressed="false"');
const middle = html;

html = head;
put('<html lang="en">', () => '<html lang="ru">');
put(/<title>[^<]*<\/title>/, () => `<title>${esc(ru.title)}</title>`);
meta('name="description"', DESC);
meta('property="og:title"', esc(ru.title));
meta('property="og:description"', OG);
meta('property="og:url"', 'https://www.facechanger.lol/ru/');
put('<link rel="canonical" href="https://www.facechanger.lol/">', () => '<link rel="canonical" href="https://www.facechanger.lol/ru/">');
put('"url":"https://www.facechanger.lol/","inLanguage":"en"', () => '"url":"https://www.facechanger.lol/ru/","inLanguage":"ru"');
head = html;

html = tail;                                  // this page lives one folder down
put("'VisageLive.zip'; // the app archive, served next to this page", () => "'/VisageLive.zip'; // the app archive");
put("= 'media/cam.webp'", () => "= '/media/cam.webp'");
put("= 'media/swap.webp'", () => "= '/media/swap.webp'");
const page = head.replace('<!DOCTYPE html>', '<!DOCTYPE html>\n<!-- Made by docs/build_ru.js from index.html. Do not edit by hand. -->') + middle + html;

if (process.argv.includes('--check')) {
  const same = fs.existsSync(out) && fs.readFileSync(out, 'utf8') === page;
  console.log(same ? 'ru/index.html is up to date' : 'ru/index.html is OUT OF DATE, run: node docs/build_ru.js');
  process.exit(same ? 0 : 1);
}
fs.mkdirSync(path.dirname(out), {recursive: true});
fs.writeFileSync(out, page);
console.log('wrote ru/index.html');
