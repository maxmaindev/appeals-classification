"""
MongoDB клієнт для завантаження даних служб для класифікації.
"""

from pymongo import MongoClient
from typing import Dict, Optional
import logging
import os
import time

logger = logging.getLogger(__name__)


class MongoDBClient:
    """Клієнт для роботи з MongoDB"""
    
    def __init__(
        self,
        uri: Optional[str] = None,
        database: Optional[str] = None,
        auth_source: Optional[str] = None
    ):
        """
        Ініціалізація MongoDB клієнта.
        
        Args:
            uri: MongoDB connection string
            database: Назва бази даних
            auth_source: База даних для аутентифікації
        """
        self.uri = uri or os.getenv("MONGODB_URI", "mongodb://admin:admin@localhost:27017")
        self.database = database or os.getenv("MONGODB_DATABASE", "citizen_appeals_ml")
        self.auth_source = auth_source or os.getenv("MONGODB_AUTH_SOURCE", "admin")
        
        # Додаємо authSource до URI якщо не присутній
        if "authSource" not in self.uri:
            separator = "&" if "?" in self.uri else "?"
            self.uri = f"{self.uri}{separator}authSource={self.auth_source}"
        
        self.client: Optional[MongoClient] = None
        self.db = None
        self.collection = None
    
    def connect(self) -> None:
        """Підключення до MongoDB"""
        try:
            logger.info(f"Підключення до MongoDB: {self.database}")
            self.client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
            
            # Тест підключення
            self.client.admin.command('ping')
            
            self.db = self.client[self.database]
            self.collection = self.db["service_embeddings"]
            
            logger.info("✅ Підключено до MongoDB")
        except Exception as e:
            logger.error(f"❌ Помилка підключення до MongoDB: {e}")
            raise
    
    def disconnect(self) -> None:
        """Відключення від MongoDB"""
        if self.client is not None:
            self.client.close()
            logger.debug("Відключено від MongoDB")
    
    def get_services_for_classification(self) -> Dict[str, str]:
        """
        Отримує служби з MongoDB для класифікації.
        
        Повертає словник {назва_служби: опис}, де опис = description + examples (через ';')
        
        Returns:
            Словник служб для класифікатора
        """
        if self.collection is None:
            raise RuntimeError("MongoDB не підключено. Викличте connect() спочатку.")
        
        start_time = time.time()
        logger.info(f"Завантаження служб з MongoDB (колекція: service_embeddings)...")
        
        try:
            # Отримуємо всі документи з колекції
            cursor = self.collection.find({})
            
            services = {}
            count = 0
            
            for doc in cursor:
                service_name = doc.get("service_name")
                description = doc.get("description", "")
                examples = doc.get("examples", [])
                
                if not service_name:
                    logger.warning(f"Пропущено документ без service_name: {doc.get('_id')}")
                    continue
                
                # Об'єднуємо description та examples через ';'
                # Це потрібно для сумісності з поточним форматом класифікатора
                combined_description = description
                if examples:
                    examples_text = "; ".join(examples)
                    if combined_description:
                        combined_description += "; " + examples_text
                    else:
                        combined_description = examples_text
                
                services[service_name] = combined_description
                count += 1
            
            elapsed_time = time.time() - start_time
            logger.info(f"✅ Отримано {count} служб з MongoDB за {elapsed_time:.3f}с")
            
            if count == 0:
                logger.warning("⚠️  MongoDB повернув порожній список служб")
            
            return services
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(f"❌ Помилка завантаження служб з MongoDB після {elapsed_time:.3f}с: {e}", exc_info=True)
            raise
    
    def get_service_count(self) -> int:
        """Повертає кількість служб в MongoDB"""
        if self.collection is None:
            return 0
        return self.collection.count_documents({})


def fetch_services_from_mongodb(
    uri: Optional[str] = None,
    database: Optional[str] = None,
    auth_source: Optional[str] = None
) -> Dict[str, str]:
    """
    Зручна функція для отримання служб з MongoDB.
    
    Args:
        uri: MongoDB connection string (опціонально)
        database: Назва бази даних (опціонально)
        auth_source: База даних для аутентифікації (опціонально)
    
    Returns:
        Словник служб для класифікатора
    """
    client = MongoDBClient(uri=uri, database=database, auth_source=auth_source)
    try:
        client.connect()
        return client.get_services_for_classification()
    finally:
        client.disconnect()

