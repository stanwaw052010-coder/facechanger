# Visage Live — сайт / website

Лендинг бесплатной программы Visage Live для замены лица на веб-камере в реальном времени (RU/EN).
Landing page for Visage Live, a free real-time webcam face swap app for Windows (RU/EN).

Статический сайт без сборки / static site, no build step:

- `index.html` — вся страница: стили, тексты на двух языках, скрипт / the whole page
- `media/cam.webp` — кадр с веб-камеры / the webcam frame
- `VisageLive.zip` — архив программы для кнопки «Скачать» / the app archive behind the Download button
- `media/swap.webp` — тот же кадр после обработки программой (синтетическое лицо) / the same frame processed by the app (synthetic face)

## Vercel

Import this repository in Vercel, Framework Preset: **Other**, no build command, output directory: root.
Every push to `main` deploys automatically.

Язык выбирается автоматически по браузеру; принудительно — `/#ru` или `/#en`.
The language follows the browser; force it with `/#ru` or `/#en`.
