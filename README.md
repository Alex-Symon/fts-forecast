# Інтелектуальна система прогнозування фінансових часових рядів

Результат реінжинірингу монолітного застосунку [Stock Market Prediction Web App](https://github.com/kaushikjadhav01/Stock-Market-Prediction-Web-App-using-Machine-Learning-And-Sentiment-Analysis) (MIT). Система порівнює кілька моделей на історичних даних і приймає модель лише тоді, коли її перевага над наївним прогнозом статистично значуща.

## Запуск

Потрібен Python 3.12 або новіший.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
flask --app "ftsforecast.web:create_app" run --port 8000
```

Порт 5000, який Flask бере за замовчуванням, на macOS часто зайнятий службою AirPlay, тому тут указано 8000.

Відкрийте http://127.0.0.1:8000 і введіть тікер `GSPC` (індекс S&P 500), `IXIC` (NASDAQ Composite) або `WTI` (ціна нафти): їхні котирування за 2013–2018 рр. є в `data/samples`, тож інтернет не потрібен. Інші тікери (наприклад `AAPL`) система запитує в Yahoo Finance.

Командний рядок: `python -m ftsforecast.cli GSPC --horizon 7`

Налаштування можна змінити у файлі `.env`: зразок є в `.env.example`. Його читає команда `flask`.

## REST API

| Запит | Відповідь |
|---|---|
| `GET /api/v1/health` | стан системи |
| `GET /api/v1/models` | увімкнені моделі |
| `GET /api/v1/forecast?ticker=GSPC&horizon=7` | прогноз, інтервал 80 %, похибки всіх моделей |

Помилки: 400 (некоректний запит), 404 (немає даних для тікера), 502 (джерело недоступне).

## Структура

```
src/ftsforecast/
  config.py       налаштування зі змінних середовища FTS_*
  domain.py       сутності та винятки
  data/           джерела котирувань (адаптери, резервування, кеш)
  models/         моделі прогнозування та їх реєстр
  evaluation/     walk-forward валідація, метрики, тест Дібольда–Маріано
  selection.py    автоматичний вибір моделі
  service.py      фасад, що поєднує модулі
  web/            сторінки, REST API, графіки
tests/            модульні, регресійні та API-тести
experiments/      скрипти, що відтворюють усі цифри пояснювальної записки
legacy/           код початкової системи для порівняння
```

## Як додати модель

Створіть файл у `src/ftsforecast/models/` з класом-нащадком `Forecaster` і декоратором `@register`, а його назву додайте до `FTS_MODELS`. Файл підключиться сам, наявний код змінювати не потрібно.

Модель LSTM вимкнено: вона поступається наївному прогнозу й збільшує час відповіді приблизно з 0,6 с до понад хвилини. Щоб увімкнути її: `pip install "tensorflow>=2.20"` і `FTS_MODELS=naive,drift,ets,arima,linear,lstm`.

## Як додати джерело даних

Створіть клас-нащадок `PriceProvider` і додайте один рядок до функції `build_provider` у `data/providers.py`. Готовий адаптер Alpha Vantage вимкнено: сервіс віддає повну історію лише за платним ключем (`FTS_PROVIDERS=csv,alphavantage`, `FTS_ALPHAVANTAGE_KEY=…`).

## Тести

```bash
python -m pytest --cov=ftsforecast --cov-branch
```

64 тести, покриття 99 %. Без TensorFlow один тест пропускається, покриття 94 %.

## Звідки цифри в пояснювальній записці

```bash
pip install -e ".[lstm,dev,experiments]"
python experiments/legacy_defects.py   # недоліки початкової системи, 3–4 хв
python experiments/compare_models.py   # вибір моделі на 60 конфігураціях, 2 хв
python experiments/code_metrics.py     # метрики коду до і після
python experiments/timing.py           # час відповіді, до 7 хв
```

Результати зберігаються поруч у файлах `results_*.json`. Час залежить від комп'ютера. Похибки LSTM можуть трохи відрізнятися на іншому процесорі, решта значень має збігтися.

Прогнози системи не є інвестиційною порадою.
