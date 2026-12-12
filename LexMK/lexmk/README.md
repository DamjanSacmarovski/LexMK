# LexMK — семантичко правно пребарување (RAG) на македонски

LexMK одговара на прашања на секојдневен јазик со точни цитати (Закон, **Член**, **Став**, страница), користејќи само пронајдени извадоци од индексирани закони и интерни правилници.

**Стек:** FastAPI · LangChain (embeddings + text splitters) · ChromaDB (постојана) · OpenAI `text-embedding-3-large` (или локален `multilingual-e5-large` / `bge-m3`) · LLM `gpt-4o-mini` (конфигурабилен) · Tailwind фронтенд сервиран од истиот сервер (еден процес, нема build чекор).

## Структура

```
lexmk/
├── app/
│   ├── config.py       # .env поставки
│   ├── embeddings.py   # OpenAI / локални embeddings (LangChain)
│   ├── store.py        # ChromaDB колекција
│   ├── ingest.py       # парсирање .pdf/.txt + chunking по „Член N“
│   ├── indexer.py      # embeddings -> Chroma, список/бришење/seed
│   ├── rag.py          # retrieve Top-4 + LLM со строг system prompt
│   ├── keyword.py      # класичен keyword-пребарувач (за споредба)
│   └── main.py         # FastAPI API + статички фронтенд
├── frontend/index.html # UI (македонски)
├── seed_data.py        # демо закони/правилник
├── requirements.txt / requirements-local.txt
├── .env.example · Dockerfile · render.yaml
```

## Локално стартување

```bash
cd lexmk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # внесете OPENAI_API_KEY
uvicorn app.main:app --reload --port 8000
```

Отворете http://localhost:8000. При прв старт, ако базата е празна, демо-податоците се вчитуваат автоматски (`AUTO_SEED=true`). Рачно: `python seed_data.py`.

**Без OpenAI (целосно локално за embeddings):**
```bash
pip install -r requirements-local.txt
# .env: EMBEDDING_PROVIDER=local, EMBEDDING_MODEL=intfloat/multilingual-e5-large
```
(LLM за одговорите сепак бара OpenAI или компатибилен API преку `OPENAI_BASE_URL`, пр. Ollama.) Ако го смените embedding-моделот, се користи нова колекција — повторно вчитајте ги документите.

## Демо-сценарио за жири

1. Таб **„Споредба: Keyword vs. LexMK“** → кликнете *„Што ми треба за да го препишам имотот на син ми?“*: лево **0 резултати**, десно Член 121 (форма на договор за дар) и Член 42 (пренос на недвижност).
2. Таб **„Пребарување (RAG)“** → истото прашање: структуриран одговор со цитати `[Закон ..., Член N]` и Топ-4 извори со % сличност.
3. Прашање надвор од документите (пр. „Колку чини виза за САД?“) → точна порака: *„Во достапните документи не е пронајдена точна информација за ова прашање.“*
4. **Админ / Додади документи** → прикачете свој `.pdf`/`.txt`; веднаш е пребарлив.

## Јавен deploy (бесплатно)

Користете **OpenAI embeddings** (`EMBEDDING_PROVIDER=openai`) — локалниот модел е премногу голем за бесплатни планови. Бесплатните планови имаат ефемерен диск, па `AUTO_SEED=true` ги враќа демо-податоците при секој старт; документи прикачени преку админ панелот се губат при рестарт (за трајност: платен диск/volume).

> ⚠ На јавен линк **задолжително** поставете `ADMIN_TOKEN`, инаку секој може да прикачува/брише документи и да троши ваш API-квота.

### Render
1. Качете го `lexmk/` на GitHub.
2. Render → **New → Blueprint** (чита `render.yaml`) или **New → Web Service → Docker**.
3. Environment: `OPENAI_API_KEY`, `ADMIN_TOKEN` (по ваш избор).
4. Deploy → добивате `https://lexmk-xxxx.onrender.com`. (Бесплатниот сервис „заспива“ по неактивност; првото отворање трае ~1 мин.)

### Hugging Face Spaces
1. New Space → SDK **Docker** → Blank.
2. Прикачете ги сите датотеки од `lexmk/` (Dockerfile во коренот). Додадете во `README.md` на Space-от заглавие: `app_port: 7860`.
3. Settings → **Variables and secrets**: секрети `OPENAI_API_KEY`, `ADMIN_TOKEN`.

### Railway
New Project → Deploy from GitHub repo → автоматски го детектира `Dockerfile`; додадете ги променливите и Generate Domain.

## API (кратко)

| Метод | Пат | Опис |
|---|---|---|
| POST | `/api/search` `{query}` | одговор + Топ-4 извори |
| POST | `/api/compare` `{query}` | keyword резултати наспроти семантички |
| GET | `/api/documents` | индексирани документи |
| POST | `/api/upload` | multipart `files`, опц. `title` (админ) |
| DELETE | `/api/documents/{id}` | бриши документ (админ) |
| POST | `/api/seed` | вчитај демо-податоци (админ) |
| GET | `/api/health` | статус |

## Напомени

- **Демо-податоците** во `seed_data.py` се скратени, поедноставени извадоци со илустративна нумерација на членови — не се официјален текст. За реална употреба прикачете ги официјалните прочистени текстови.
- Chunking препознава наслови од типот `Член 42` на почеток на ред; документи без членови се делат по делови со метаподатоци `Дел N`. Скенирани PDF-ови (слики) бараат OCR пред прикачување.
- LLM е со `temperature=0` и строг системски промпт (само контекст, секогаш цитат, фиксна порака кога нема одговор). Одговорите не се правен совет.
