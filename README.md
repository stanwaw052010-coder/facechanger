<p align="center">
  <img src="docs/banner_ru.jpg" alt="Visage Live — новое лицо прямо в эфире" width="100%">
</p>

<h1 align="center">Visage Live</h1>

<p align="center">
  <b>Меняй лицо на веб-камере в реальном времени.</b><br>
  Стримы, Discord, Telegram, Zoom — все видят новое лицо, а не тебя.<br>
  <b>Бесплатно. Навсегда. Без регистрации. Прямо на твоём ПК.</b>
</p>

<p align="center">
  <a href="https://github.com/stanwaw052010-coder/facechanger/raw/main/VisageLive.zip"><img alt="Скачать v1.3.0" src="https://img.shields.io/badge/%E2%AC%87%20%D0%A1%D0%BA%D0%B0%D1%87%D0%B0%D1%82%D1%8C-v1.3.0-8f6bff?style=for-the-badge"></a>
  <a href="https://facechanger.vercel.app"><img alt="Сайт" src="https://img.shields.io/badge/%D0%A1%D0%B0%D0%B9%D1%82-facechanger.vercel.app-4d8dff?style=for-the-badge"></a>
  <img alt="Цена: 0 ₽" src="https://img.shields.io/badge/%D0%A6%D0%B5%D0%BD%D0%B0-0%20%E2%82%BD-3fd39a?style=for-the-badge">
  <img alt="Windows 10 и 11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-1e1e28?style=for-the-badge">
  <a href="LICENSE"><img alt="Лицензия MIT" src="https://img.shields.io/badge/%D0%9B%D0%B8%D1%86%D0%B5%D0%BD%D0%B7%D0%B8%D1%8F-MIT-5b6170?style=for-the-badge"></a>
  <a href="https://github.com/stanwaw052010-coder/facechanger/stargazers"><img alt="Звёзды" src="https://img.shields.io/github/stars/stanwaw052010-coder/facechanger?style=for-the-badge&color=f5c542&label=%E2%AD%90"></a>
</p>

<p align="center">
  <img src="docs/demo.gif" alt="Кадр с веб-камеры, 106 точек трекинга и новое лицо" width="440"><br>
  <sub>Настоящий кадр с веб-камеры → 106 точек трекинга → новое лицо. Это реальный результат программы.<br>Новое лицо синтетическое: такого человека не существует.</sub>
</p>

<p align="center">
  <a href="README.en.md">🇬🇧 English</a> ·
  <a href="#-установка-в-3-шага">Установка</a> ·
  <a href="#-стрим-discord-и-telegram">Стрим и звонки</a> ·
  <a href="#-faq">FAQ</a> ·
  <a href="https://facechanger.vercel.app">Сайт</a>
</p>

---

## ⚡ В двух словах

Загружаешь **одно фото** → жмёшь **Start Camera** → через пару секунд на твоей вебке уже другое лицо. Оно моргает, улыбается, говорит и поворачивает голову вместе с тобой.

Дальше выбираешь камеру **OBS Virtual Camera** в Discord, Telegram, Zoom или OBS — и новое лицо уже в эфире. Для стримов, созвонов, роликов и для тех, кто просто не хочет светить своё лицо.

Никаких облаков, подписок и «бесплатно 3 дня». Всё работает на твоём компьютере.

## 🔥 Что внутри

| | |
|---|---|
| 🆓 **0 ₽. По-настоящему** | Ни подписки, ни триала, ни аккаунта, ни рекламы, ни «PRO-версии». Исходный код лежит прямо в этом репозитории. |
| 🎥 **Это просто камера** | Видео уходит в *OBS Virtual Camera* — её видят OBS, Discord, Telegram, Zoom, Google Meet, Teams и браузер. |
| 😉 **Живая мимика** | Моргание, улыбка, речь и повороты головы переносятся на новое лицо. Можно оставить свой рот (зубы и язык), чтобы речь выглядела совсем естественно. |
| 🧲 **Лицо не плавает** | В версии 1.3 движение головы и мимика сглаживаются отдельно. На нашем тесте сползание лица −58%, дрожание во время речи −71%. |
| 🌙 **Темно? Пофиг** | Режим слабого света держит до 30 FPS в тёмной комнате, где обычная вебка падает до 15 (если камера поддерживает ручную выдержку). |
| 🛡️ **Щит лица** | Не успела замена — кадр размывается. Твоё настоящее лицо не утечёт в эфир даже на секунду. |
| 🔒 **Всё локально** | Ни один кадр не уходит в интернет. Сеть нужна только при установке, чтобы скачать модели. |
| 🧠 **Автокачество** | На NVIDIA сама включает детализацию 256 px, а если видеокарта не тянет — сама снижает. По желанию есть улучшение лица GFPGAN. |
| 🎬 **Запись в один клик** | MP4 и PNG прямо из программы, режим «до / после» с ползунком. Готовый контент для TikTok и Reels. |
| 🔌 **Не падает** | Выдернул камеру или её заняла другая программа? Visage Live сама переподключится и продолжит. |

## 🎯 Где работает

| Где | Что сделать |
|---|---|
| **OBS → Twitch, YouTube, Kick, VK Видео** | *Источники* → **+** → *Устройство захвата видео* → **OBS Virtual Camera** |
| **Discord** | *Настройки* → *Голос и видео* → *Камера* → **OBS Virtual Camera** |
| **Telegram Desktop** | в настройках видеозвонка выбери камеру **OBS Virtual Camera** |
| **Zoom, Google Meet, Teams** | *Настройки видео* → *Камера* → **OBS Virtual Camera** |
| **TikTok, Reels, Shorts** | записывай ролик кнопкой **Record** прямо в программе |

## 🚀 Установка в 3 шага

1. Поставь **Python 3.12** с [python.org](https://www.python.org/downloads/windows/) и отметь галочку *Add python.exe to PATH*. Или одной командой: `winget install Python.Python.3.12`.
2. **[Скачай VisageLive.zip](https://github.com/stanwaw052010-coder/facechanger/raw/main/VisageLive.zip)** (0,3 МБ) и распакуй, например, в `C:\VisageLive`. Только не в OneDrive и не в *Program Files*.
3. Запусти **`install.bat`**. Он сам:
   - найдёт твою видеокарту и поставит нужный движок: CUDA для NVIDIA, DirectML для AMD и Intel, иначе CPU;
   - проверит видеокарту в деле, а если CUDA не заведётся — переключится на DirectML;
   - покажет лицензии моделей и после твоего согласия скачает их (около 470 МБ);
   - создаст ярлык на рабочем столе.

Запускаешь ярлык → кидаешь фото лица → **Start Camera**. Всё.

> Для NVIDIA установщик скачивает ещё около 2,3 ГБ библиотек CUDA — CUDA Toolkit ставить не нужно, хватит обычного драйвера.

## 🎥 Стрим, Discord и Telegram

1. Один раз поставь бесплатную **[OBS Studio](https://obsproject.com/download)**. Она добавит в систему камеру *OBS Virtual Camera*. Запускать OBS потом не обязательно.
2. В Visage Live нажми **Virtual Cam** (или `Ctrl+B`).
3. В Discord, Telegram, Zoom или OBS выбери камеру **OBS Virtual Camera**. Готово — зрители видят новое лицо.

> 💡 Не нажимай в самой OBS «Запустить виртуальную камеру», пока работает Visage Live: это устройство принимает только одного отправителя.

**Горячие клавиши:** `Space` — камера, `Ctrl+B` — виртуальная камера, `Ctrl+R` — запись, `Ctrl+S` — скриншот, `F11` — полный экран.

## 💻 Что нужно

| | Минимум | Чтобы летало (25–30 FPS) |
|---|---|---|
| Система | Windows 10 или 11, 64 бит | Windows 11 |
| Видеокарта | не обязательна: на процессоре работает, но само лицо обновляется примерно раз в секунду | **NVIDIA GTX 1660 / RTX 2060 и новее** (RTX 50 — драйвер 580+) |
| AMD и Intel | Radeon и Arc через DirectML | |
| ОЗУ | 8 ГБ | 16 ГБ |
| Диск | около 1 ГБ | около 3 ГБ для NVIDIA (4 ГБ свободно на время установки) |
| Камера | любая USB или встроенная | 720p, 30 FPS |

## 🎬 Промо-ролики

Вертикальные ролики 9:16 по 46 секунд — для TikTok, Reels, Shorts и Telegram-каналов:

- [Ролик на русском с озвучкой](promo/visage_live_ad_ru.mp4)
- [Promo in English](promo/visage_live_ad_en.mp4)

## ❓ FAQ

<details><summary><b>Это правда бесплатно? В чём подвох?</b></summary><br>
Подвоха нет. Нет платной версии, подписки, пробного периода и аккаунта. Весь исходный код лежит в папке <code>app/</code> — можешь сам посмотреть, что делает программа.
</details>

<details><summary><b>Моё видео куда-то отправляется?</b></summary><br>
Нет. Всё обрабатывается на твоём компьютере. В интернет программа выходит только при установке — за компонентами и моделями.
</details>

<details><summary><b>У меня всего 15 FPS. Почему?</b></summary><br>
Чаще всего тормозит сама вебка: в тёмной комнате она удлиняет выдержку и падает до 15 FPS. Включи <b>Low-light mode</b> в разделе <i>Camera</i>. Если упирается именно камера, программа сама об этом скажет и предложит решение.
</details>

<details><summary><b>Лицо плавает или мерцает</b></summary><br>
Обновись до 1.3 — там новый трекинг. Если ещё заметно, сдвинь ползунок <b>Tracking stability</b> вправо и добавь немного света.
</details>

<details><summary><b>Без NVIDIA работает?</b></summary><br>
Да: AMD и Intel работают через DirectML, любой современный процессор — в облегчённом режиме. Но для плавного стрима нужна видеокарта: на процессоре само лицо обновляется примерно раз в секунду.
</details>

<details><summary><b>А на Mac или Linux?</b></summary><br>
Программа сделана и проверена под Windows 10 и 11. Вручную её можно запустить и на других системах (см. <a href="app/README.md">app/README.md</a>), но установщик рассчитан на Windows.
</details>

<details><summary><b>Можно использовать в коммерческих проектах?</b></summary><br>
Код — да, он под лицензией MIT. А вот модели лиц InsightFace разрешены только для некоммерческого использования, поэтому зарабатывать на программе вместе с ними нельзя.
</details>

## ⚖️ Одно правило

Только **своё лицо** — или лицо человека, который **согласился**. Не обманывай людей, не выдавай себя за другого и не используй программу для мошенничества.

Метка *«AI-generated face»* на записях, скриншотах и виртуальной камере включена по умолчанию — оставь её, когда публикуешь контент.

## ⭐ Зашло? Поставь звезду

Visage Live бесплатная и без рекламы. Звезда — это один клик, но именно звёзды поднимают проект в поиске и рекомендациях GitHub. Так его найдут другие стримеры, а у проекта будет повод развиваться дальше.

<p align="center">
  <a href="https://github.com/stanwaw052010-coder/facechanger"><b>⭐ Поставить звезду</b></a> ·
  скинь ссылку другу-стримеру ·
  закинь в свой Telegram-чат
</p>

## 📁 Что в репозитории

| Путь | Что там |
|---|---|
| [`app/`](app/) | исходный код программы (Python, PySide6, ONNX Runtime) и [подробная инструкция](app/README.md) на английском |
| [`VisageLive.zip`](VisageLive.zip) | готовый архив для установки |
| `index.html`, `media/` | сайт [facechanger.vercel.app](https://facechanger.vercel.app) |
| `docs/`, `promo/` | картинки для README и промо-ролики |
| [`LICENSE`](LICENSE) | лицензия MIT на код |

## 🙌 На чём сделано

[InsightFace](https://github.com/deepinsight/insightface) (SCRFD, 2d106det, ArcFace, inswapper) · [GFPGAN](https://github.com/TencentARC/GFPGAN) · [ONNX Runtime](https://onnxruntime.ai) · [OpenCV](https://opencv.org) · [PySide6](https://doc.qt.io/qtforpython-6/) · [pyvirtualcam](https://github.com/letmaik/pyvirtualcam) · [OBS Studio](https://obsproject.com)

## 📄 Лицензия

Код Visage Live открыт под лицензией **[MIT](LICENSE)**: его можно свободно использовать, менять и распространять, в том числе в своих проектах. Нужно только сохранить уведомление об авторстве из файла `LICENSE`.

Модели ИИ в эту лицензию не входят: программа скачивает их отдельно, и у каждой своя лицензия. Модели InsightFace разрешены **только для некоммерческого использования**, GFPGAN — Apache-2.0. Подробности в [app/README.md](app/README.md#3-ai-models-and-licences).

<p align="center"><sub>Visage Live 1.3.0 · Windows 10 и 11 · сделано для стримеров</sub></p>
