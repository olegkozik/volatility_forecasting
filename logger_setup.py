import logging
import os
from logging.handlers import RotatingFileHandler
import threading


class ThreadSafeRotatingFileHandler(RotatingFileHandler):
    """Потокобезопасная версия RotatingFileHandler"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()

    def emit(self, record):
        with self._lock:
            super().emit(record)

    def doRollover(self):
        super().doRollover()


def setup_logger(
        name: str = None,
        log_dir: str = 'logs',
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
        level: int = logging.INFO
) -> logging.Logger:
    """
    Настраивает логгер с одним файлом на модуль.

    Args:
        name: Имя логгера (обычно __name__). Определяет имя файла.
        log_dir: Директория для логов
        max_bytes: Максимальный размер файла до ротации
        backup_count: Количество резервных копий
        level: Уровень логирования

    Returns:
        Настроенный логгер (один экземпляр на имя)
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)

    # Если логгер уже настроен, возвращаем его (не очищаем обработчики)
    if logger.hasHandlers():
        return logger

    logger.setLevel(level)

    # Имя файла: если name None или пустой, используем "default"
    if not name:
        safe_name = "default"
    else:
        safe_name = name.replace(":", "_").replace(" ", "_")

    log_file = os.path.join(log_dir, f"{safe_name}.log")

    # Используем потокобезопасный обработчик с ротацией
    file_handler = ThreadSafeRotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)s | %(threadName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Предотвращаем распространение логов в родительские логгеры
    logger.propagate = False

    return logger


def get_symbol_logger(symbol: str) -> logging.Logger:
    """
    Создает или возвращает логгер для конкретного символа в папке logs/execution.
    """
    log_dir = os.path.join('logs', 'execution')
    os.makedirs(log_dir, exist_ok=True)

    logger_name = f"exec_{symbol}"
    logger = logging.getLogger(logger_name)

    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)
    log_file = os.path.join(log_dir, f"{symbol}.log")

    file_handler = ThreadSafeRotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False

    return logger