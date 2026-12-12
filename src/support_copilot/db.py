import logging
import os

import psycopg

logger = logging.getLogger(__name__)


def save_prediction(model_version, question_words, intent, confidence, action, reason):
    url = os.environ.get("DATABASE_URL")
    if not url:
        return

    try:
        with psycopg.connect(url, connect_timeout=2) as connection:
            connection.execute(
                """
                INSERT INTO predictions
                    (model_version, question_words, intent, confidence, action, reason)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (model_version, question_words, intent, confidence, action, reason),
            )
    except psycopg.Error:
        logger.exception("Could not store the prediction")
