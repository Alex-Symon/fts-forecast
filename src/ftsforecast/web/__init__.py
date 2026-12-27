"""Вебшар: фабрика застосунку Flask."""

from __future__ import annotations

import logging

from flask import Flask

from ..service import ForecastService, build_service


def create_app(service: ForecastService | None = None) -> Flask:
    """Створити застосунок; у тестах сервіс можна підмінити."""
    from .routes import api, pages  # pylint: disable=import-outside-toplevel

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    app = Flask(__name__)
    app.json.ensure_ascii = False  # кирилиця у відповідях API лишається читабельною
    app.json.sort_keys = False
    app.extensions["forecast_service"] = service or build_service()
    app.register_blueprint(api)
    app.register_blueprint(pages)
    return app
