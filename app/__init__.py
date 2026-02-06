import os

from flask import Flask

from app.config import Config
from app.models import Database


def create_app(config: Config | None = None) -> Flask:
    """Flask application factory.

    Creates and configures the Flask app, ensures required directories
    exist, initializes the database, and will later wire in routes.
    """
    app = Flask(__name__)

    if config is None:
        config = Config()

    # Set secret key for session/flash support
    app.secret_key = "story-narrator-dev-key"

    # Store config on the app for access by other modules
    app.config["NARRATOR_CONFIG"] = config

    # Initialize generation progress tracking dict
    app.config["GENERATION_PROGRESS"] = {}

    # Ensure data/ and output/ directories exist
    os.makedirs(os.path.dirname(config.database_path) or "data", exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)

    # Initialize database and create tables on first run
    db = Database(config.database_path)
    db.init_db()
    app.config["DATABASE"] = db

    # Register routes blueprint
    from app.routes import bp as routes_bp

    app.register_blueprint(routes_bp)

    return app
