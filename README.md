# Прогнозування фінансових часових рядів

Вебзастосунок прогнозує ціну закриття акцій, індексів, сировини та валют на 1–30 днів. Він порівнює кілька моделей на історичних даних і обирає складнішу лише тоді, коли її перевага над наївним прогнозом статистично значуща.

Проєкт є результатом реінжинірингу [Stock Market Prediction Web App](https://github.com/kaushikjadhav01/Stock-Market-Prediction-Web-App-using-Machine-Learning-And-Sentiment-Analysis) (автор Kaushik Jadhav, ліцензія MIT). Код початкової системи збережено в `legacy/` для порівняння.

## Запуск

Потрібен Python 3.12 або новіший.

```bash
git clone https://github.com/Alex-Symon/fts-forecast.git
cd fts-forecast
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
flask --app "ftsforecast.web:create_app" run --port 8000
```

Відкрийте http://127.0.0.1:8000 і введіть тікер, наприклад `AAPL`. Дані завантажуються з Yahoo Finance. Для `GSPC`, `IXIC` і `WTI` інтернет не потрібен: їхні архівні котирування лежать у `data/samples`.

Прогноз у терміналі: `python -m ftsforecast.cli GSPC --horizon 7`

## Моделі

Наївний прогноз, випадкове блукання з дрейфом, експоненційне згладжування, ARIMA, лінійна регресія. LSTM вимкнено за замовчуванням, бо вона працює повільно й поступається наївному прогнозу. Щоб увімкнути її, встановіть `tensorflow>=2.20` і додайте `lstm` до `FTS_MODELS`.

Налаштування задають змінні середовища `FTS_*`, зразок є у файлі `.env.example`.

## REST API

| Запит | Відповідь |
|---|---|
| `GET /api/v1/forecast?ticker=GSPC&horizon=7` | прогноз, інтервал 80 %, похибки моделей |
| `GET /api/v1/models` | увімкнені моделі |
| `GET /api/v1/health` | стан системи |

## Структура

```
src/ftsforecast/
  data/           джерела котирувань
  models/         моделі прогнозування
  evaluation/     перевірка точності та статистичний тест
  selection.py    автоматичний вибір моделі
  service.py      сервіс, що поєднує модулі
  web/            сторінки, REST API, графіки
tests/            автоматичні тести
experiments/      експерименти та їхні результати
legacy/           початкова система
```

## Тести

```bash
python -m pytest
```

## Ліцензія

[MIT](LICENSE). Прогнози системи не є інвестиційною порадою.
