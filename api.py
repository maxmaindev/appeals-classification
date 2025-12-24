"""
REST API сервер для класифікації звернень громадян.

Запуск:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Документація API буде доступна за адресою:
    http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
from classifier import CitizenRequestClassifier, ClassificationResult
from mongodb_client import MongoDBClient, fetch_services_from_mongodb
import logging
import os
import time
from datetime import datetime
from collections import deque

# Конфігурація
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://admin:admin@localhost:27017")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "citizen_appeals_ml")
MONGODB_AUTH_SOURCE = os.getenv("MONGODB_AUTH_SOURCE", "admin")
CACHE_PATH = os.getenv("CACHE_PATH", "embeddings_cache.pkl")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))

# Налаштування логування
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class SyncRequest(BaseModel):
    """Запит на синхронізацію з MongoDB"""
    mongodb_uri: Optional[str] = Field(
        default=None,
        description="MongoDB URI. Якщо не вказано, використовується змінна оточення"
    )

class SyncResponse(BaseModel):
    """Відповідь після синхронізації"""
    success: bool
    services_count: int
    message: str

# Створюємо FastAPI додаток
app = FastAPI(
    title="API класифікації звернень громадян",
    description="Автоматична маршрутизація звернень до відповідних міських служб",
    version="1.0.0"
)

# Дозволяємо CORS для фронтенду
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальний класифікатор
classifier: Optional[CitizenRequestClassifier] = None

# Історія класифікацій (зберігається в пам'яті, обмежена розміром)
# Максимальна кількість записів в історії
MAX_HISTORY_SIZE = int(os.getenv("MAX_CLASSIFICATION_HISTORY", "1000"))
classification_history: deque = deque(maxlen=MAX_HISTORY_SIZE)


# ============================================================================
# Helper функції
# ============================================================================

def ensure_classifier_ready() -> CitizenRequestClassifier:
    """Перевіряє, чи класифікатор готовий до роботи"""
    if not classifier or not classifier.model:
        raise HTTPException(status_code=503, detail="Класифікатор не готовий")
    return classifier


def format_top_alternatives(result: ClassificationResult, top_n: int = 3) -> list[dict]:
    """Формує список топ-N альтернативних служб"""
    return [
        {"service": name, "confidence": score}
        for name, score in list(result.all_scores.items())[:top_n]
    ]


# ============================================================================
# Pydantic моделі для API
# ============================================================================

class ClassifyRequest(BaseModel):
    """Запит на класифікацію звернення"""
    text: str = Field(..., min_length=3, max_length=5000, description="Текст звернення")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "На вулиці Шевченка не горять ліхтарі вже тиждень"}
            ]
        }
    }


class ClassifyBatchRequest(BaseModel):
    """Запит на класифікацію кількох звернень"""
    texts: list[str] = Field(..., min_length=1, max_length=100, description="Список звернень")


class ClassificationResponse(BaseModel):
    """Відповідь з результатом класифікації"""
    service: str = Field(..., description="Назва служби")
    confidence: float = Field(..., description="Рівень впевненості (0-1)")
    needs_moderation: bool = Field(..., description="Чи потрібна ручна модерація")
    top_alternatives: list[dict] = Field(..., description="Топ-3 альтернативні служби")


class BatchClassificationResponse(BaseModel):
    """Відповідь з результатами класифікації пакету"""
    results: list[ClassificationResponse]
    total: int
    auto_classified: int
    needs_moderation: int


class ServiceInfo(BaseModel):
    """Інформація про службу"""
    name: str
    description: str


class AddServiceRequest(BaseModel):
    """Запит на додавання нової служби"""
    name: str = Field(..., min_length=2, max_length=100)
    description: str = Field(..., min_length=10, max_length=1000)


class UpdateServiceRequest(BaseModel):
    """Запит на оновлення опису служби"""
    name: str = Field(..., min_length=2, max_length=100)
    additional_text: str = Field(..., min_length=5, max_length=500)


class HealthResponse(BaseModel):
    """Відповідь про стан системи"""
    status: str
    model_loaded: bool
    services_count: int


class ClassificationHistoryEntry(BaseModel):
    """Запис в історії класифікації"""
    id: int
    text: str
    service: str
    confidence: float
    needs_moderation: bool
    top_alternatives: list[dict]
    timestamp: datetime
    processing_time_ms: float


class ClassificationHistoryResponse(BaseModel):
    """Відповідь з історією класифікацій"""
    entries: List[ClassificationHistoryEntry]
    total: int
    page: int
    limit: int


# ============================================================================
# Ендпоінти API
# ============================================================================

@app.post("/sync", response_model=SyncResponse, tags=["Система"])
async def sync_services(request: Optional[SyncRequest] = None, http_request: Request = None):
    """
    Синхронізує служби з MongoDB.
    
    Завантажує актуальний список служб з MongoDB та перераховує ембедінги.
    """
    start_time = time.time()
    client_ip = http_request.client.host if http_request and http_request.client else "system"
    
    ensure_classifier_ready()
    
    try:
        # Завантаження з MongoDB
        logger.info(f"[{client_ip}] POST /sync - синхронізація з MongoDB")
        mongodb_uri = request.mongodb_uri if request and request.mongodb_uri else MONGODB_URI
        logger.info(f"MongoDB URI: {mongodb_uri}")
        
        services = fetch_services_from_mongodb(
            uri=mongodb_uri,
            database=MONGODB_DATABASE,
            auth_source=MONGODB_AUTH_SOURCE
        )
        
        if not services:
            logger.error("MongoDB повернув порожній список служб")
            raise HTTPException(status_code=400, detail="MongoDB повернув порожній список служб")
        
        logger.info(f"Оновлення класифікатора з {len(services)} службами...")
        
        # Оновлюємо служби та перераховуємо ембедінги
        old_services_count = len(classifier.services)
        classifier.services = services
        classifier._create_service_embeddings()
        
        if classifier.cache_path:
            classifier._save_cache()
            logger.debug("Кеш оновлено")
        
        elapsed_time = time.time() - start_time
        logger.info(
            f"[{client_ip}] Синхронізацію завершено: {old_services_count} → {len(services)} служб за {elapsed_time:.2f}с"
        )
        
        return SyncResponse(
            success=True,
            services_count=len(services),
            message=f"Синхронізовано {len(services)} служб"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        elapsed_time = time.time() - start_time
        logger.error(f"[{client_ip}] Несподівана помилка синхронізації після {elapsed_time:.3f}с: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Помилка синхронізації: {str(e)}")
    
@app.on_event("startup")
async def startup_event():
    """Завантаження моделі при старті сервера"""
    startup_start = time.time()
    logger.info("=" * 60)
    logger.info("Запуск сервісу класифікації")
    logger.info("=" * 60)
    logger.info(f"MONGODB_URI: {MONGODB_URI}")
    logger.info(f"MONGODB_DATABASE: {MONGODB_DATABASE}")
    logger.info(f"CACHE_PATH: {CACHE_PATH}")
    logger.info(f"CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
    logger.info(f"LOG_LEVEL: {LOG_LEVEL}")
    
    global classifier
    
    # 1. Отримуємо служби з MongoDB
    try:
        logger.info(f"Завантаження служб з MongoDB: {MONGODB_URI}/{MONGODB_DATABASE}")
        services = fetch_services_from_mongodb(
            uri=MONGODB_URI,
            database=MONGODB_DATABASE,
            auth_source=MONGODB_AUTH_SOURCE
        )
        logger.info(f"✅ Отримано {len(services)} служб з MongoDB")
        
        if not services:
            logger.error("MongoDB повернув порожній список служб")
            raise ValueError("MongoDB повернув порожній список служб")
        
        logger.debug(f"Служби: {', '.join(list(services.keys())[:5])}{'...' if len(services) > 5 else ''}")
        
    except Exception as e:
        logger.error(f"❌ Помилка отримання служб з MongoDB: {e}", exc_info=True)
        raise RuntimeError(f"Не вдалося отримати служби з MongoDB: {e}")
    
    # 2. Створюємо класифікатор з отриманими службами
    logger.info("Створення класифікатора...")
    classifier = CitizenRequestClassifier(
        services=services,
        cache_path=CACHE_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )
    
    # 3. Завантажуємо модель та створюємо ембедінги
    try:
        classifier.load_model()
        startup_time = time.time() - startup_start
        logger.info("=" * 60)
        logger.info(f"✅ Класифікатор готовий до роботи (час ініціалізації: {startup_time:.2f}с)")
        logger.info("=" * 60)
    except Exception as e:
        logger.error(f"❌ Помилка завантаження моделі: {e}", exc_info=True)
        raise


@app.get("/health", response_model=HealthResponse, tags=["Система"])
async def health_check():
    """Перевірка стану системи"""
    is_ready = classifier is not None and classifier.model is not None
    return HealthResponse(
        status="healthy" if is_ready else "not_ready",
        model_loaded=is_ready,
        services_count=len(classifier.services) if classifier else 0
    )


@app.post("/classify", response_model=ClassificationResponse, tags=["Класифікація"])
async def classify_request(request: ClassifyRequest, http_request: Request):
    """
    Класифікує одне звернення громадянина.
    
    Повертає найбільш відповідну службу та рівень впевненості.
    Якщо впевненість нижче порогу, позначає звернення для ручної модерації.
    """
    start_time = time.time()
    client_ip = http_request.client.host if http_request.client else "unknown"
    text_preview = request.text[:50] + "..." if len(request.text) > 50 else request.text
    
    logger.info(f"[{client_ip}] POST /classify - текст: '{text_preview}'")
    
    try:
        clf = ensure_classifier_ready()
        result = clf.classify(request.text)
        
        elapsed_time = time.time() - start_time
        logger.info(
            f"[{client_ip}] Класифікація завершена: служба='{result.service}', "
            f"впевненість={result.confidence:.2%}, модерація={'так' if result.needs_moderation else 'ні'}, "
            f"час={elapsed_time:.3f}с"
        )
        
        # Зберігаємо в історію
        history_entry = {
            "id": len(classification_history) + 1,
            "text": request.text,
            "service": result.service,
            "confidence": result.confidence,
            "needs_moderation": result.needs_moderation,
            "top_alternatives": format_top_alternatives(result, top_n=3),
            "timestamp": datetime.now(),
            "processing_time_ms": elapsed_time * 1000
        }
        classification_history.append(history_entry)
        
        return ClassificationResponse(
            service=result.service,
            confidence=result.confidence,
            needs_moderation=result.needs_moderation,
            top_alternatives=format_top_alternatives(result, top_n=3)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        elapsed_time = time.time() - start_time
        logger.error(f"[{client_ip}] Помилка класифікації (час: {elapsed_time:.3f}с): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Помилка класифікації: {str(e)}")


@app.post("/classify/batch", response_model=BatchClassificationResponse, tags=["Класифікація"])
async def classify_batch(request: ClassifyBatchRequest, http_request: Request):
    """
    Класифікує пакет звернень (до 100 одночасно).
    
    Ефективніше для обробки великої кількості звернень.
    """
    start_time = time.time()
    client_ip = http_request.client.host if http_request.client else "unknown"
    
    logger.info(f"[{client_ip}] POST /classify/batch - {len(request.texts)} звернень")
    
    try:
        clf = ensure_classifier_ready()
        results = clf.classify_batch(request.texts)
        
        response_results = [
            ClassificationResponse(
                service=result.service,
                confidence=result.confidence,
                needs_moderation=result.needs_moderation,
                top_alternatives=format_top_alternatives(result, top_n=3)
            )
            for result in results
        ]
        
        auto_count = sum(1 for r in results if not r.needs_moderation)
        moderation_count = len(results) - auto_count
        
        elapsed_time = time.time() - start_time
        avg_time_per_request = elapsed_time / len(results) if results else 0
        
        logger.info(
            f"[{client_ip}] Пакетна класифікація завершена: {len(results)} звернень, "
            f"авто: {auto_count}, модерація: {moderation_count}, "
            f"час: {elapsed_time:.3f}с"
        )
        
        # Зберігаємо в історію (кожне звернення окремо)
        for i, (text, result) in enumerate(zip(request.texts, results)):
            history_entry = {
                "id": len(classification_history) + 1,
                "text": text,
                "service": result.service,
                "confidence": result.confidence,
                "needs_moderation": result.needs_moderation,
                "top_alternatives": format_top_alternatives(result, top_n=3),
                "timestamp": datetime.now(),
                "processing_time_ms": avg_time_per_request * 1000
            }
            classification_history.append(history_entry)
        
        return BatchClassificationResponse(
            results=response_results,
            total=len(results),
            auto_classified=auto_count,
            needs_moderation=moderation_count
        )
        
    except HTTPException:
        raise
    except Exception as e:
        elapsed_time = time.time() - start_time
        logger.error(f"[{client_ip}] Помилка пакетної класифікації (час: {elapsed_time:.3f}с): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Помилка пакетної класифікації: {str(e)}")


@app.get("/services", response_model=list[ServiceInfo], tags=["Служби"])
async def list_services():
    """Повертає список всіх доступних служб"""
    clf = ensure_classifier_ready()
    
    return [
        ServiceInfo(
            name=name,
            description=desc[:200] + "..." if len(desc) > 200 else desc
        )
        for name, desc in clf.services.items()
    ]


@app.post("/services", response_model=ServiceInfo, tags=["Служби"])
async def add_service(request: AddServiceRequest):
    """Додає нову службу до системи"""
    clf = ensure_classifier_ready()
    
    if request.name in clf.services:
        raise HTTPException(status_code=400, detail=f"Служба '{request.name}' вже існує")
    
    clf.add_service(request.name, request.description)
    
    return ServiceInfo(name=request.name, description=request.description)


@app.put("/services", tags=["Служби"])
async def update_service(request: UpdateServiceRequest):
    """
    Оновлює опис служби, додаючи новий текст.
    
    Використовуйте для покращення класифікації на основі реальних звернень.
    """
    clf = ensure_classifier_ready()
    
    if request.name not in clf.services:
        raise HTTPException(status_code=404, detail=f"Служба '{request.name}' не знайдена")
    
    clf.update_service_description(request.name, request.additional_text)
    
    return {"message": f"Службу '{request.name}' оновлено"}


@app.get("/services/{service_name}/examples", tags=["Служби"])
async def get_service_examples(service_name: str):
    """Повертає приклади звернень для конкретної служби"""
    clf = ensure_classifier_ready()
    
    if service_name not in clf.services:
        raise HTTPException(status_code=404, detail=f"Служба '{service_name}' не знайдена")
    
    description = clf.services[service_name]
    keywords = description.split()
    
    return {
        "service": service_name,
        "keywords": keywords[:20],
        "full_description": description
    }


@app.get("/classifications/history", response_model=ClassificationHistoryResponse, tags=["Класифікація"])
async def get_classification_history(
    page: int = Query(1, ge=1, description="Номер сторінки"),
    limit: int = Query(50, ge=1, le=200, description="Кількість записів на сторінці"),
    service: Optional[str] = Query(None, description="Фільтр за службою"),
    needs_moderation: Optional[bool] = Query(None, description="Фільтр за потребою модерації")
):
    """
    Повертає історію класифікацій.
    
    Доступно тільки для адмінів (перевірка на фронтенді).
    """
    logger.info(f"Запит історії класифікацій: page={page}, limit={limit}, service={service}, needs_moderation={needs_moderation}")
    
    # Фільтруємо історію
    filtered_history = list(classification_history)
    
    if service:
        filtered_history = [entry for entry in filtered_history if entry.get("service") == service]
    
    if needs_moderation is not None:
        filtered_history = [entry for entry in filtered_history if entry.get("needs_moderation") == needs_moderation]
    
    # Сортуємо за часом (нові спочатку)
    filtered_history.sort(key=lambda x: x.get("timestamp", datetime.min), reverse=True)
    
    # Пагінація
    total = len(filtered_history)
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit
    paginated_history = filtered_history[start_idx:end_idx]
    
    logger.info(f"Повертаємо {len(paginated_history)} записів з {total} (сторінка {page})")
    
    return ClassificationHistoryResponse(
        entries=[
            ClassificationHistoryEntry(**entry)
            for entry in paginated_history
        ],
        total=total,
        page=page,
        limit=limit
    )


# ============================================================================
# Запуск сервера
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)