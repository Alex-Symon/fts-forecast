"""Маршрути вебінтерфейсу та REST API."""

from __future__ import annotations

from flask import (
    Blueprint,
    current_app,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from ..domain import DataNotFound, ForecastError, InvalidRequest
from ..service import ForecastService
from .charts import forecast_svg
from .serializers import to_dict

api = Blueprint("api", __name__, url_prefix="/api/v1")
pages = Blueprint("pages", __name__)


def _service() -> ForecastService:
    return current_app.extensions["forecast_service"]


def _arguments() -> tuple[str, int]:
    try:
        horizon = int(request.args.get("horizon", 7))
    except ValueError:
        raise InvalidRequest("Горизонт має бути цілим числом") from None
    return request.args.get("ticker", ""), horizon


def _describe(error: ForecastError) -> tuple[int, str]:
    if isinstance(error, InvalidRequest):
        return 400, str(error)
    if isinstance(error, DataNotFound):
        return 404, "Дані для цього тікера не знайдено"
    return 502, "Джерело даних тимчасово недоступне"


@api.get("/health")
def health():
    """Перевірка працездатності."""
    return jsonify(status="ok")


@api.get("/models")
def models():
    """Перелік увімкнених моделей."""
    return jsonify(_service().models())


@api.get("/forecast")
def forecast():
    """Прогноз у форматі JSON."""
    return jsonify(to_dict(_service().forecast(*_arguments())))


@api.errorhandler(ForecastError)
def api_error(error: ForecastError):
    """Помилки API повертаються як JSON."""
    status, message = _describe(error)
    return jsonify(error=message), status


@pages.get("/")
def index():
    """Головна сторінка."""
    return render_template("index.html", models=_service().models())


@pages.get("/forecast")
def forecast_page():
    """Сторінка з прогнозом."""
    ticker, horizon = _arguments()
    result = _service().forecast(ticker, horizon)
    chart = forecast_svg(_service().series(ticker), result)
    titles = {score.name: score.title for score in result.report.scores}
    return render_template("result.html", result=result, chart=chart, titles=titles)


@pages.post("/insertintotable")
def legacy_form():
    """Маршрут початкової системи, залишений для зворотної сумісності."""
    ticker = request.form.get("nm", "")
    return redirect(url_for("pages.forecast_page", ticker=ticker, horizon=7), code=303)


@pages.errorhandler(ForecastError)
def page_error(error: ForecastError):
    """Помилки сторінок показуються над формою."""
    status, message = _describe(error)
    return (
        render_template("index.html", models=_service().models(), error=message),
        status,
    )
