import logging

from django.apps import AppConfig

logger = logging.getLogger(__name__)


class SearchConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "search"

    def ready(self) -> None:
        # init() is idempotent (guard at top) and pymilvus.connections.connect
        # is safe to call twice. Don't crash on connect failure — views will
        # surface 503 instead.
        try:
            from . import milvus_client
            milvus_client.init()
        except Exception as exc:  # noqa: BLE001
            logger.warning("milvus_init_skipped | exc=%s", exc)
